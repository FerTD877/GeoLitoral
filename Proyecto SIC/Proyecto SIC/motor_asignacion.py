"""
motor_asignacion.py
===================
Motor algorítmico de asignación de familias a zonas receptoras.

Componentes (según Características del Proyecto):
  1. Índice de Urgencia vectorizado con NumPy.
  2. Merge Sort explícito (estable, O(N log N)) de mayor a menor urgencia.
  3. Backtracking por lotes (ventanas de 5-8 familias) con poda Branch & Bound.
  4. Tablas hash (dict) para descontar capacidad_personas y vacantes en O(1).
  5. Plan B (Fallback / ruta pendular) para familias sin cupo habitacional.

Uso:
    python motor_asignacion.py [datos_laguaira.json] [--lote 6]
"""
import argparse
import json
import time

import numpy as np

from generador import construir_grafo_vial
from rutas_contingencia import calcular_todas_rutas, construir_guia_decision

# --------------------------------------------------------------------------
# PARÁMETROS (fáciles de ajustar en la defensa)
# --------------------------------------------------------------------------
W1_DANO = 0.45           # peso del daño normalizado
W2_VULN = 0.35           # peso de la vulnerabilidad
W3_AYUDA = 0.20          # peso (resta) de la ayuda ya recibida
TAM_LOTE = 6             # ventana del backtracking (5 a 8)

# Umbrales duros de abastecimiento según score de vulnerabilidad
# (score >= clave  =>  indice_abastecimiento >= valor). Se evalúa de mayor a menor.
UMBRALES_ABASTECIMIENTO = [(0.70, 0.75), (0.40, 0.55), (0.0, 0.30)]


def umbral_abastecimiento(score_vulnerabilidad: float) -> float:
    for score_min, umbral in UMBRALES_ABASTECIMIENTO:
        if score_vulnerabilidad >= score_min:
            return umbral
    return UMBRALES_ABASTECIMIENTO[-1][1]


# --------------------------------------------------------------------------
# 1. ÍNDICE DE URGENCIA (NumPy vectorizado)
# --------------------------------------------------------------------------
def calcular_urgencia(nivel_dano, score_vulnerabilidad, ayuda,
                      w1=W1_DANO, w2=W2_VULN, w3=W3_AYUDA) -> np.ndarray:
    """
    Urgencia = w1*Daño_norm + w2*Vulnerabilidad_norm - w3*Ayuda
    con Daño_norm = (nivel_dano - 1) / 4. El resultado se reescala a [0, 1]
    usando sus cotas teóricas [-w3, w1+w2] para que sea comparable.
    """
    dano_norm = (np.asarray(nivel_dano, dtype=float) - 1.0) / 4.0
    vuln = np.asarray(score_vulnerabilidad, dtype=float)
    ayuda = np.asarray(ayuda, dtype=float)
    bruta = w1 * dano_norm + w2 * vuln - w3 * ayuda
    return (bruta + w3) / (w1 + w2 + w3)


# --------------------------------------------------------------------------
# 2. MERGE SORT (explícito, estable, O(N log N) en el peor caso)
# --------------------------------------------------------------------------
def merge_sort(indices, clave):
    """
    Ordena `indices` de MAYOR a MENOR clave[i]. Es estable: ante empate
    conserva el orden original (se toma primero el elemento de la izquierda).
    """
    if len(indices) <= 1:
        return list(indices)
    medio = len(indices) // 2
    izq = merge_sort(indices[:medio], clave)
    der = merge_sort(indices[medio:], clave)
    return _mezclar(izq, der, clave)


def _mezclar(izq, der, clave):
    resultado, i, j = [], 0, 0
    while i < len(izq) and j < len(der):
        if clave[izq[i]] >= clave[der[j]]:      # '>=' garantiza estabilidad
            resultado.append(izq[i]); i += 1
        else:
            resultado.append(der[j]); j += 1
    resultado.extend(izq[i:])
    resultado.extend(der[j:])
    return resultado


# --------------------------------------------------------------------------
# ESTADO EN TIEMPO REAL (tablas hash)
# --------------------------------------------------------------------------
def construir_estado(zonas_receptoras: list) -> dict:
    """{parroquia: {capacidad, capacidad_inicial, abastecimiento, vacantes{sector: n}}}"""
    return {
        z["parroquia_destino"]: {
            "capacidad": int(z["capacidad_personas"]),
            "capacidad_inicial": int(z["capacidad_personas"]),
            "abastecimiento": float(z["indice_abastecimiento"]),
            "vacantes": dict(z["vacantes_por_sector"]),
            "vacantes_iniciales": dict(z["vacantes_por_sector"]),
        }
        for z in zonas_receptoras
    }


def es_viable(familia: dict, parroquia: str, estado: dict) -> bool:
    """Restricciones duras de poda (todas O(1))."""
    z = estado[parroquia]
    return (z["capacidad"] >= familia["integrantes"]
            and z["vacantes"].get(familia["sector_laboral"], 0) >= 1
            and z["abastecimiento"] >= umbral_abastecimiento(familia["score_vulnerabilidad"]))


def _reservar(familia, parroquia, estado):
    z = estado[parroquia]
    z["capacidad"] -= familia["integrantes"]
    z["vacantes"][familia["sector_laboral"]] -= 1


def _liberar(familia, parroquia, estado):
    z = estado[parroquia]
    z["capacidad"] += familia["integrantes"]
    z["vacantes"][familia["sector_laboral"]] += 1


# --------------------------------------------------------------------------
# 3. BACKTRACKING POR LOTES CON PODA (Branch & Bound)
# --------------------------------------------------------------------------
def backtracking_lote(lote: list, estado: dict, matriz: np.ndarray, idx_parroquia: dict,
                      parroquias: list):
    """
    Busca la asignación óptima de un lote de familias (ya ordenadas por urgencia).
    Función objetivo (lexicográfica): 1) maximizar personas reubicadas,
    2) minimizar distancia total de traslado.
    Cada familia puede ir a una parroquia viable o quedar sin cupo (-> Plan B).

    Poda:
      * Dura: sólo se ramifica hacia parroquias que cumplen capacidad, vacante y
        abastecimiento (descarte inmediato del resto).
      * Cota (Bound): personas_actuales + personas de las familias restantes que
        aún tengan algún destino viable; si no supera al mejor, se corta la rama.
        Con igual cota de personas se corta si la distancia ya no puede mejorar.
    Devuelve (asignacion {id_familia: parroquia|None}, personas, distancia, nodos).
    """
    n = len(lote)
    mejor = {"personas": -1, "distancia": float("inf"), "asig": [None] * n}
    actual = [None] * n
    nodos = [0]

    def candidatos(f):
        o = idx_parroquia[f["parroquia_origen"]]
        cands = [p for p in parroquias if es_viable(f, p, estado)]
        cands.sort(key=lambda p: matriz[o, idx_parroquia[p]])    # cercanos primero
        return cands

    def bt(k, personas, dist):
        nodos[0] += 1
        restantes = lote[k:]
        cands = {i: candidatos(f) for i, f in enumerate(restantes)}
        posibles = sum(restantes[i]["integrantes"] for i, c in cands.items() if c)
        cota = personas + posibles
        # --- PODA por cota ---
        if cota < mejor["personas"]:
            return
        if cota == mejor["personas"] and dist >= mejor["distancia"]:
            return
        if k == n:
            if personas > mejor["personas"] or (personas == mejor["personas"] and dist < mejor["distancia"]):
                mejor.update(personas=personas, distancia=dist, asig=list(actual))
            return

        f = lote[k]
        o = idx_parroquia[f["parroquia_origen"]]
        for p in cands[0]:
            _reservar(f, p, estado)                   # O(1)
            actual[k] = p
            bt(k + 1, personas + f["integrantes"], dist + matriz[o, idx_parroquia[p]])
            _liberar(f, p, estado)                    # backtrack O(1)
        actual[k] = None                              # rama: sin cupo -> Plan B
        bt(k + 1, personas, dist)

    bt(0, 0, 0.0)
    asignacion = {lote[i]["id_familia"]: mejor["asig"][i] for i in range(n)}
    return asignacion, mejor["personas"], mejor["distancia"], nodos[0]


# --------------------------------------------------------------------------
# 5. PLAN B - FALLBACK (ruta pendular)
# --------------------------------------------------------------------------
def plan_b(familia: dict, estado: dict, matriz: np.ndarray, idx_parroquia: dict,
           parroquias: list, descontar_vacante: bool = True):
    """
    Función determinista para familias sin cupo habitacional: elige la parroquia
    MÁS CERCANA (matriz de distancias) con vacante laboral activa en su sector y
    abastecimiento compatible. NO descuenta capacidad_personas (vivienda).
    Si ninguna cumple, devuelve una contingencia asistencial (sin empleo) hacia la
    parroquia más cercana con abastecimiento compatible (o la mejor abastecida),
    de modo que ninguna familia quede sin respuesta.
    Devuelve (parroquia, tipo)  con tipo in {"PLAN_B", "CONTINGENCIA"}.
    """
    o = idx_parroquia[familia["parroquia_origen"]]
    umbral = umbral_abastecimiento(familia["score_vulnerabilidad"])
    orden = sorted(parroquias, key=lambda p: (matriz[o, idx_parroquia[p]], p))   # determinista

    for p in orden:
        z = estado[p]
        if z["vacantes"].get(familia["sector_laboral"], 0) >= 1 and z["abastecimiento"] >= umbral:
            if descontar_vacante:
                z["vacantes"][familia["sector_laboral"]] -= 1
            return p, "PLAN_B"

    for p in orden:                                   # contingencia sin empleo
        if estado[p]["abastecimiento"] >= umbral:
            return p, "CONTINGENCIA"
    return max(parroquias, key=lambda p: estado[p]["abastecimiento"]), "CONTINGENCIA"


# --------------------------------------------------------------------------
# PIPELINE COMPLETO
# --------------------------------------------------------------------------
def preparar_familias(familias_raw: list) -> list:
    """Aplana la vulnerabilidad y añade urgencia (vectorizada)."""
    fams = []
    for f in familias_raw:
        g = dict(f)
        g["score_vulnerabilidad"] = f["vulnerabilidad"]["score_vulnerabilidad"]
        g["etiquetas"] = list(f["vulnerabilidad"]["etiquetas"])
        fams.append(g)
    urg = calcular_urgencia([f["nivel_dano"] for f in fams],
                            [f["score_vulnerabilidad"] for f in fams],
                            [f["ayuda_recibida"] for f in fams])
    for f, u in zip(fams, urg):
        f["urgencia"] = float(u)
    return fams


def ejecutar_asignacion(datos: dict, tam_lote: int = TAM_LOTE) -> dict:
    if not 5 <= tam_lote <= 8:
        raise ValueError("El tamaño de lote debe estar entre 5 y 8 familias")
    t0 = time.perf_counter()

    parroquias = datos["parroquias"]
    idx = {p: i for i, p in enumerate(parroquias)}
    matriz = np.array(datos["matriz_distancias_km"], dtype=float)
    grafo_vial = datos.get("grafo_vial_km") or construir_grafo_vial()
    rutas_cache = calcular_todas_rutas(grafo_vial)
    estado = construir_estado(datos["zonas_receptoras"])
    familias = preparar_familias(datos["familias_afectadas"])

    # Prioridad: Merge Sort sobre el arreglo de urgencias
    urgencias = [f["urgencia"] for f in familias]
    orden = merge_sort(list(range(len(familias))), urgencias)
    ordenadas = [familias[i] for i in orden]

    resultados, nodos_total = [], 0
    for ini in range(0, len(ordenadas), tam_lote):
        lote = ordenadas[ini: ini + tam_lote]
        asig, _, _, nodos = backtracking_lote(lote, estado, matriz, idx, parroquias)
        nodos_total += nodos
        # 1) aplicar primero TODA la solución óptima del lote (Plan A)...
        for f in lote:
            if asig[f["id_familia"]] is not None:
                _reservar(f, asig[f["id_familia"]], estado)
        # 2) ...y después el Plan B para las familias sin cupo (por urgencia)
        for f in lote:
            destino = asig[f["id_familia"]]
            tipo = "PLAN_A"
            if destino is None:
                destino, tipo = plan_b(f, estado, matriz, idx, parroquias)
            resultados.append({
                "id_familia": f["id_familia"],
                "parroquia_origen": f["parroquia_origen"],
                "integrantes": f["integrantes"],
                "nivel_dano": f["nivel_dano"],
                "ayuda_recibida": f["ayuda_recibida"],
                "score_vulnerabilidad": f["score_vulnerabilidad"],
                "sector_laboral": f["sector_laboral"],
                "urgencia": round(f["urgencia"], 4),
                "prioridad": len(resultados) + 1,
                "lote": ini // tam_lote + 1,
                "tipo_asignacion": tipo,
                "parroquia_destino": destino,
                "distancia_km": float(matriz[idx[f["parroquia_origen"]], idx[destino]]),
            })

    # Enriquecer casos en CONTINGENCIA con diagnóstico explícito, opciones y escalas
    por_id = {f["id_familia"]: f for f in familias}
    for r in resultados:
        if r["tipo_asignacion"] == "CONTINGENCIA":
            fam = por_id[r["id_familia"]]
            umbral = umbral_abastecimiento(fam["score_vulnerabilidad"])
            guia = construir_guia_decision(
                fam, estado, matriz, idx, parroquias, grafo_vial,
                umbral, top=3, rutas_cache=rutas_cache,
            )
            r["motivo_contingencia"] = {
                "codigo": guia["diagnostico"]["codigo"],
                "detalle": guia["diagnostico"]["detalle"],
            }
            r["opciones_contingencia"] = guia["opciones"]

    verificar_invariantes(estado)
    return {
        "resultados": resultados,
        "estado_final": estado,
        "metricas_motor": {
            "familias": len(familias),
            "tam_lote": tam_lote,
            "nodos_backtracking": nodos_total,
            "tiempo_ms": round((time.perf_counter() - t0) * 1000, 2),
        },
    }


def verificar_invariantes(estado: dict):
    """Revisión técnica: nunca cupos ni vacantes negativos."""
    for p, z in estado.items():
        assert z["capacidad"] >= 0, f"capacidad negativa en {p}"
        assert all(v >= 0 for v in z["vacantes"].values()), f"vacante negativa en {p}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datos", nargs="?", default="datos_laguaira.json")
    ap.add_argument("--lote", type=int, default=TAM_LOTE)
    ap.add_argument("--salida", default="resultados_asignacion.json")
    a = ap.parse_args()

    with open(a.datos, encoding="utf-8") as f:
        datos = json.load(f)
    out = ejecutar_asignacion(datos, a.lote)
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    res = out["resultados"]
    n = len(res)
    por_tipo = {t: sum(r["tipo_asignacion"] == t for r in res) for t in ("PLAN_A", "PLAN_B", "CONTINGENCIA")}
    pers_total = sum(r["integrantes"] for r in res)
    pers_a = sum(r["integrantes"] for r in res if r["tipo_asignacion"] == "PLAN_A")
    m = out["metricas_motor"]
    print(f"Asignación completada en {m['tiempo_ms']} ms "
          f"({m['nodos_backtracking']} nodos, lotes de {m['tam_lote']})")
    for t, c in por_tipo.items():
        print(f"  {t:<13}: {c:>4} familias ({100 * c / n:.1f}%)")
    print(f"  Personas reubicadas con vivienda (Plan A): {pers_a}/{pers_total} ({100 * pers_a / pers_total:.1f}%)")
    cont = [r for r in res if r["tipo_asignacion"] == "CONTINGENCIA"]
    if cont:
        print(f"  Motivos en CONTINGENCIA ({len(cont)} familias):")
        ej = cont[0]
        print(f"    - {ej['motivo_contingencia']['detalle']}")
    print(f"Resultados guardados en {a.salida}")


if __name__ == "__main__":
    main()
