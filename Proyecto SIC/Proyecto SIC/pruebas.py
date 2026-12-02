"""
pruebas.py - Revisión técnica (paso 'Validar eficiencia').
Ejecutar:  python pruebas.py
"""
import itertools
import json
import random
import time

import numpy as np

import motor_asignacion as m
from generador import MATRIZ_DISTANCIAS, PARROQUIAS, construir_grafo_vial, generar_base_datos
from recomendador import sugerir_destino
from rutas_contingencia import calcular_todas_rutas, ruta_con_escalas


def test_merge_sort():
    rng = random.Random(1)
    for _ in range(200):
        claves = [rng.choice([0.1, 0.5, 0.5, 0.9]) for _ in range(rng.randint(0, 40))]
        res = m.merge_sort(list(range(len(claves))), claves)
        esperado = sorted(range(len(claves)), key=lambda i: -claves[i])   # sorted() es estable
        assert res == esperado, "Merge Sort no coincide (orden o estabilidad)"
    print("OK  Merge Sort: orden descendente y estable (200 casos aleatorios)")


def test_backtracking_optimo_vs_fuerza_bruta():
    datos = generar_base_datos(40, seed=3)
    parro = datos["parroquias"]
    idx = {p: i for i, p in enumerate(parro)}
    matriz = np.array(datos["matriz_distancias_km"], float)
    fams = m.preparar_familias(datos["familias_afectadas"])
    for inicio in range(0, 30, 6):
        lote = fams[inicio:inicio + 5]
        estado = m.construir_estado(datos["zonas_receptoras"])
        _, pers, dist, _ = m.backtracking_lote(lote, estado, matriz, idx, parro)
        # fuerza bruta
        mejor = (-1, 1e9)
        for combo in itertools.product(parro + [None], repeat=len(lote)):
            est = m.construir_estado(datos["zonas_receptoras"])
            ok, p_tot, d_tot = True, 0, 0.0
            for f, d in zip(lote, combo):
                if d is None:
                    continue
                if not m.es_viable(f, d, est):
                    ok = False; break
                m._reservar(f, d, est)
                p_tot += f["integrantes"]; d_tot += matriz[idx[f["parroquia_origen"]], idx[d]]
            if ok and (p_tot > mejor[0] or (p_tot == mejor[0] and d_tot < mejor[1])):
                mejor = (p_tot, d_tot)
        assert (pers, dist) == mejor, f"Backtracking no es óptimo: {(pers, dist)} vs {mejor}"
    print("OK  Backtracking con poda = fuerza bruta (óptimo en personas y distancia)")


def test_invariantes_y_cobertura():
    for seed in range(5):
        datos = generar_base_datos(300, seed)
        for lote in (5, 6, 7, 8):
            out = m.ejecutar_asignacion(datos, lote)          # verifica negativos internamente
            res = out["resultados"]
            assert len(res) == 300 and len({r["id_familia"] for r in res}) == 300
            assert all(r["parroquia_destino"] for r in res), "familia sin respuesta"
            # Plan A: ocupación coincide con el estado (Plan B no toca vivienda)
            ocupadas = sum(r["integrantes"] for r in res if r["tipo_asignacion"] == "PLAN_A")
            usadas = sum(z["capacidad_inicial"] - z["capacidad"] for z in out["estado_final"].values())
            assert ocupadas == usadas, "Plan B está descontando vivienda"
            # restricciones duras respetadas
            for r in res:
                if r["tipo_asignacion"] == "PLAN_A":
                    z = out["estado_final"][r["parroquia_destino"]]
                    assert z["abastecimiento"] >= m.umbral_abastecimiento(r["score_vulnerabilidad"])
    print("OK  Sin cupos/vacantes negativos, 0 familias sin respuesta, Plan B no usa vivienda (5 semillas x 4 lotes)")


def test_casos_borde():
    datos = generar_base_datos(300, 42)
    # familia numerosa sin ninguna parroquia con cupo suficiente -> Plan B/contingencia
    datos["familias_afectadas"][0].update(integrantes=9)
    for z in datos["zonas_receptoras"]:
        z["capacidad_personas"] = min(z["capacidad_personas"], 8)
    out = m.ejecutar_asignacion(datos)
    f0 = next(r for r in out["resultados"] if r["id_familia"] == datos["familias_afectadas"][0]["id_familia"])
    assert f0["tipo_asignacion"] != "PLAN_A"
    # sector sin vacantes en ninguna parte -> contingencia
    datos = generar_base_datos(50, 1)
    for z in datos["zonas_receptoras"]:
        z["vacantes_por_sector"]["pesca"] = 0
    out = m.ejecutar_asignacion(datos)
    assert all(r["tipo_asignacion"] == "CONTINGENCIA" for r in out["resultados"] if r["sector_laboral"] == "pesca")
    print("OK  Casos borde: familia numerosa y sector sin vacantes")


def test_reproducibilidad():
    assert generar_base_datos(300, 42) == generar_base_datos(300, 42)
    assert generar_base_datos(300, 42) != generar_base_datos(300, 43)
    print("OK  Reproducibilidad con semilla")


def test_tiempos():
    datos = generar_base_datos(300, 42)
    t = []
    for _ in range(5):
        t0 = time.perf_counter(); m.ejecutar_asignacion(datos, 8); t.append((time.perf_counter() - t0) * 1000)
    print(f"OK  Tiempo (300 familias, lote=8): mejor {min(t):.1f} ms, peor {max(t):.1f} ms")
    grande = generar_base_datos(3000, 42)
    t0 = time.perf_counter(); m.ejecutar_asignacion(grande, 6)
    print(f"OK  Escalabilidad: 3000 familias en {(time.perf_counter() - t0) * 1000:.0f} ms")


def test_grafo_vial_y_contingencia():
    grafo = construir_grafo_vial()
    rutas = calcular_todas_rutas(grafo)
    for i, ori in enumerate(PARROQUIAS):
        for j, dst in enumerate(PARROQUIAS):
            assert rutas[ori][dst][0] == float(MATRIZ_DISTANCIAS[i, j]), (ori, dst)

    datos = generar_base_datos(300, 42)
    out = m.ejecutar_asignacion(datos, 6)
    cont = [r for r in out["resultados"] if r["tipo_asignacion"] == "CONTINGENCIA"]
    assert len(cont) > 0, "Se esperaban casos de contingencia para probar diagnóstico"
    for r in cont:
        assert r["motivo_contingencia"]["codigo"] and r["motivo_contingencia"]["detalle"]
        assert len(r["opciones_contingencia"]) >= 1
        for op in r["opciones_contingencia"]:
            camino = op["ruta_tramos"]["parroquias"]
            assert camino[0] == r["parroquia_origen"] and camino[-1] == op["parroquia"]
            for ap in op["puntos_apoyo_intermedios"]:
                assert ap["parroquia"] in camino[1:-1]

    # Consulta individual en recomendador sobre un caso en contingencia
    perfil = {
        "parroquia_origen": "El Junko",
        "integrantes": 3,
        "nivel_dano": 4,
        "ayuda_recibida": 0.2,
        "sector_laboral": "agricultura",
        "score_vulnerabilidad": 0.60,
    }
    rec = sugerir_destino(perfil, out["estado_final"], datos["matriz_distancias_km"],
                          datos["parroquias"], grafo_vial=grafo, rutas_cache=rutas)
    assert rec["tipo"] == "CONTINGENCIA"
    assert rec["diagnostico"]["codigo"] == "cupos_bloqueados_por_abastecimiento"
    assert any(o["brecha_abastecimiento"] > 0 and o["cupo_tras_asignar"] >= 0 for o in rec["opciones"])
    ruta_ej = ruta_con_escalas("El Junko", "Carayaca", grafo, out["estado_final"], rutas)
    assert len(ruta_ej["puntos_apoyo_intermedios"]) >= 1
    print("OK  Grafo vial 11x11, diagnóstico del 3%, opciones con brecha y puntos intermedios de apoyo")


if __name__ == "__main__":
    test_merge_sort()
    test_backtracking_optimo_vs_fuerza_bruta()
    test_invariantes_y_cobertura()
    test_casos_borde()
    test_reproducibilidad()
    test_tiempos()
    test_grafo_vial_y_contingencia()
    print("\nTodas las pruebas pasaron.")
