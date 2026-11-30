"""
recomendador.py
===============
Demo interactiva en consola: perfil de familia -> Top 3 destinos viables
(o ruta de contingencia / Plan B) con justificación numérica.

El estado de las zonas es el vigente tras ejecutar el motor sobre las ~300
familias (cupos y vacantes que REALMENTE quedan disponibles).

Uso:
    python recomendador.py              # interactivo
    python recomendador.py --demo       # 4 perfiles de ejemplo (para el pitch)
    python recomendador.py --inicial    # usa la oferta inicial, sin descontar nada
"""
import argparse
import json

import numpy as np

from generador import SECTORES, calcular_score_vulnerabilidad
from motor_asignacion import (calcular_urgencia, construir_estado, ejecutar_asignacion,
                              umbral_abastecimiento)


def _score_ruta(distancia, d_max, abastecimiento, holgura):
    """Puntaje de ranking en [0,1]: cercanía 50% + abastecimiento 30% + holgura de cupo 20%."""
    return 0.5 * (1 - distancia / d_max) + 0.3 * abastecimiento + 0.2 * holgura


def sugerir_destino(perfil_familia: dict, estado_zonas: dict, matriz_distancias, parroquias: list,
                    top: int = 3) -> dict:
    """
    Consulta la disponibilidad vigente y devuelve el Top 3 de parroquias viables
    (Plan A) o, si no hay cupo habitacional, la ruta de contingencia (Plan B).

    perfil_familia: parroquia_origen, integrantes, nivel_dano (1-5), ayuda_recibida (0-1),
                    score_vulnerabilidad (0-1), sector_laboral
    """
    matriz = np.asarray(matriz_distancias, dtype=float)
    idx = {p: i for i, p in enumerate(parroquias)}
    o = idx[perfil_familia["parroquia_origen"]]
    sector = perfil_familia["sector_laboral"]
    umbral = umbral_abastecimiento(perfil_familia["score_vulnerabilidad"])
    d_max = float(matriz.max())

    urgencia = float(calcular_urgencia(perfil_familia["nivel_dano"],
                                       perfil_familia["score_vulnerabilidad"],
                                       perfil_familia["ayuda_recibida"]))

    def ficha(p, z):
        return {
            "parroquia": p,
            "distancia_km": float(matriz[o, idx[p]]),
            "cupo_restante_personas": z["capacidad"],
            "cupo_tras_asignar": z["capacidad"] - perfil_familia["integrantes"],
            "abastecimiento": z["abastecimiento"],
            "umbral_requerido": umbral,
            "vacantes_sector": z["vacantes"].get(sector, 0),
        }

    # ---- Plan A: restricciones duras (poda) ----
    viables = []
    for p in parroquias:
        z = estado_zonas[p]
        if (z["capacidad"] >= perfil_familia["integrantes"]
                and z["vacantes"].get(sector, 0) >= 1 and z["abastecimiento"] >= umbral):
            f = ficha(p, z)
            holgura = f["cupo_tras_asignar"] / max(1, z["capacidad_inicial"])
            f["puntaje"] = round(_score_ruta(f["distancia_km"], d_max, z["abastecimiento"], holgura), 3)
            viables.append(f)
    if viables:
        viables.sort(key=lambda f: (-f["puntaje"], f["distancia_km"], f["parroquia"]))
        return {"tipo": "PLAN_A", "urgencia": round(urgencia, 3), "umbral_abastecimiento": umbral,
                "opciones": viables[:top]}

    # ---- Plan B (ruta pendular): más cercana con vacante + abastecimiento, sin cupo de vivienda ----
    pendulares = [ficha(p, estado_zonas[p]) for p in sorted(parroquias, key=lambda q: (matriz[o, idx[q]], q))
                  if estado_zonas[p]["vacantes"].get(sector, 0) >= 1
                  and estado_zonas[p]["abastecimiento"] >= umbral]
    if pendulares:
        return {"tipo": "PLAN_B", "urgencia": round(urgencia, 3), "umbral_abastecimiento": umbral,
                "opciones": pendulares[:top]}

    # ---- Contingencia asistencial: sin empleo disponible en su sector ----
    asistenciales = [ficha(p, estado_zonas[p]) for p in sorted(parroquias, key=lambda q: (matriz[o, idx[q]], q))
                     if estado_zonas[p]["abastecimiento"] >= umbral]
    if not asistenciales:
        mejor = max(parroquias, key=lambda q: estado_zonas[q]["abastecimiento"])
        asistenciales = [ficha(mejor, estado_zonas[mejor])]
    return {"tipo": "CONTINGENCIA", "urgencia": round(urgencia, 3), "umbral_abastecimiento": umbral,
            "opciones": asistenciales[:top]}


def imprimir_recomendacion(perfil: dict, rec: dict):
    print("\n" + "=" * 68)
    print(f" Familia de {perfil['integrantes']} personas | origen: {perfil['parroquia_origen']} | "
          f"sector: {perfil['sector_laboral']}")
    print(f" Daño {perfil['nivel_dano']}/5 | ayuda previa {perfil['ayuda_recibida']:.2f} | "
          f"vulnerabilidad {perfil['score_vulnerabilidad']:.2f} -> Índice de Urgencia: {rec['urgencia']:.3f}")
    print(f" Abastecimiento mínimo exigido: {rec['umbral_abastecimiento']:.2f}")
    print("=" * 68)

    titulos = {
        "PLAN_A": "TOP {n} DESTINOS VIABLES (vivienda + abastecimiento + empleo)",
        "PLAN_B": "SIN CUPO HABITACIONAL -> RUTA PENDULAR (Plan B, no ocupa vivienda)",
        "CONTINGENCIA": "SIN VACANTE EN SU SECTOR -> CONTINGENCIA ASISTENCIAL (abastecimiento cercano)",
    }
    print(titulos[rec["tipo"]].format(n=len(rec["opciones"])))
    for i, o in enumerate(rec["opciones"], 1):
        print(f"\n {i}. {o['parroquia']}")
        print(f"    Distancia:      {o['distancia_km']:.0f} km")
        if rec["tipo"] == "PLAN_A":
            print(f"    Cupo restante:  {o['cupo_restante_personas']} personas "
                  f"(quedarían {o['cupo_tras_asignar']})")
        print(f"    Abastecimiento: {o['abastecimiento']:.2f}  (exigido ≥ {o['umbral_requerido']:.2f})")
        print(f"    Vacantes en '{perfil['sector_laboral']}': {o['vacantes_sector']}")
        if "puntaje" in o:
            print(f"    Puntaje:        {o['puntaje']:.3f}")


# --------------------------------------------------------------------------
# Entrada interactiva
# --------------------------------------------------------------------------
def _pedir(msg, validar, error):
    while True:
        v = input(msg).strip()
        try:
            return validar(v)
        except (ValueError, KeyError):
            print("  ✗", error)


def _si_no(v):
    v = v.lower()
    if v in ("s", "si", "sí", "y"):
        return True
    if v in ("n", "no", ""):
        return False
    raise ValueError


def pedir_perfil(parroquias: list) -> dict:
    print("\nParroquias:", ", ".join(f"{i + 1}) {p}" for i, p in enumerate(parroquias)))
    origen = _pedir("Parroquia de origen (número o nombre): ",
                    lambda v: parroquias[int(v) - 1] if v.isdigit() else
                    next(p for p in parroquias if p.lower() == v.lower()),
                    "Parroquia no válida.")
    integrantes = _pedir("Número de integrantes (1-12): ",
                         lambda v: int(v) if 1 <= int(v) <= 12 else 1 / 0, "Ingrese un entero entre 1 y 12.")
    dano = _pedir("Nivel de daño de la vivienda (1-5): ",
                  lambda v: int(v) if 1 <= int(v) <= 5 else 1 / 0, "Ingrese un entero entre 1 y 5.")
    ayuda = _pedir("Ayuda recibida (0.0 - 1.0): ",
                   lambda v: float(v) if 0 <= float(v) <= 1 else 1 / 0, "Ingrese un decimal entre 0 y 1.")
    ninos = _pedir("¿Hay niños? (s/n): ", _si_no, "Responda s o n.")
    mayores = _pedir("¿Hay adultos mayores? (s/n): ", _si_no, "Responda s o n.")
    medicos = _pedir("¿Hay necesidades médicas? (s/n): ", _si_no, "Responda s o n.")
    print("Sectores:", ", ".join(f"{i + 1}) {s}" for i, s in enumerate(SECTORES)))
    sector = _pedir("Sector laboral (número o nombre): ",
                    lambda v: SECTORES[int(v) - 1] if v.isdigit() else
                    next(s for s in SECTORES if s == v.lower()), "Sector no válido.")
    return {"parroquia_origen": origen, "integrantes": integrantes, "nivel_dano": dano,
            "ayuda_recibida": ayuda, "sector_laboral": sector,
            "score_vulnerabilidad": calcular_score_vulnerabilidad(ninos, mayores, medicos)}


PERFILES_DEMO = [
    {"parroquia_origen": "Catia La Mar", "integrantes": 4, "nivel_dano": 5, "ayuda_recibida": 0.1,
     "sector_laboral": "comercio", "score_vulnerabilidad": 0.70},       # crítica, con niños + médicos
    {"parroquia_origen": "Naiguatá", "integrantes": 3, "nivel_dano": 3, "ayuda_recibida": 0.5,
     "sector_laboral": "pesca", "score_vulnerabilidad": 0.0},
    {"parroquia_origen": "La Guaira", "integrantes": 9, "nivel_dano": 4, "ayuda_recibida": 0.2,
     "sector_laboral": "logistica_portuaria", "score_vulnerabilidad": 0.6},   # familia numerosa
    {"parroquia_origen": "Carayaca", "integrantes": 2, "nivel_dano": 2, "ayuda_recibida": 0.8,
     "sector_laboral": "educacion", "score_vulnerabilidad": 0.3},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="datos_laguaira.json")
    ap.add_argument("--demo", action="store_true", help="ejecuta perfiles de ejemplo")
    ap.add_argument("--inicial", action="store_true", help="usa la oferta inicial (sin asignaciones previas)")
    a = ap.parse_args()

    with open(a.datos, encoding="utf-8") as f:
        datos = json.load(f)
    parroquias, matriz = datos["parroquias"], datos["matriz_distancias_km"]
    if a.inicial:
        estado = construir_estado(datos["zonas_receptoras"])
        print("Estado: oferta inicial.")
    else:
        out = ejecutar_asignacion(datos)
        estado = out["estado_final"]
        print(f"Estado vigente tras asignar {out['metricas_motor']['familias']} familias "
              f"({out['metricas_motor']['tiempo_ms']} ms).")

    if a.demo:
        for perfil in PERFILES_DEMO:
            imprimir_recomendacion(perfil, sugerir_destino(perfil, estado, matriz, parroquias))
        return

    print("\n=== RECOMENDADOR DE DESTINO - La Guaira ===")
    while True:
        perfil = pedir_perfil(parroquias)
        imprimir_recomendacion(perfil, sugerir_destino(perfil, estado, matriz, parroquias))
        if not _pedir("\n¿Consultar otra familia? (s/n): ", _si_no, "Responda s o n."):
            break


if __name__ == "__main__":
    main()
