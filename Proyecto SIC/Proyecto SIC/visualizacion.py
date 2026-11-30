"""
visualizacion.py
================
Análisis con Pandas y 3 gráficos ejecutivos con Matplotlib:
  1. Impacto vs. ayuda recibida por parroquia de origen.
  2. Balance de ocupación por parroquia receptora.
  3. Distribución laboral y de contingencia (Plan A / Plan B / contingencia por sector).

Uso:
    python visualizacion.py [datos_laguaira.json] [--salida graficos]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")                     # genera PNG sin necesitar pantalla
import matplotlib.pyplot as plt
import pandas as pd

from motor_asignacion import ejecutar_asignacion

COLORES = {"PLAN_A": "#2E7D32", "PLAN_B": "#F9A825", "CONTINGENCIA": "#C62828"}
ETIQUETAS = {"PLAN_A": "Plan A (vivienda + empleo)", "PLAN_B": "Plan B (ruta pendular)",
             "CONTINGENCIA": "Contingencia asistencial"}


# --------------------------------------------------------------------------
# MÉTRICAS (Pandas)
# --------------------------------------------------------------------------
def calcular_metricas(df: pd.DataFrame, estado: dict) -> dict:
    tot_f, tot_p = len(df), df["integrantes"].sum()
    es_a = df["tipo_asignacion"] == "PLAN_A"
    es_b = df["tipo_asignacion"] == "PLAN_B"
    es_c = df["tipo_asignacion"] == "CONTINGENCIA"

    ocup = pd.DataFrame({
        "parroquia": list(estado),
        "capacidad_inicial": [z["capacidad_inicial"] for z in estado.values()],
        "capacidad_restante": [z["capacidad"] for z in estado.values()],
    })
    ocup["ocupadas"] = ocup["capacidad_inicial"] - ocup["capacidad_restante"]
    ocup["ocupacion_pct"] = 100 * ocup["ocupadas"] / ocup["capacidad_inicial"]

    return {
        "pct_familias_reubicadas_planA": round(100 * es_a.sum() / tot_f, 1),
        "pct_personas_reubicadas_planA": round(100 * df.loc[es_a, "integrantes"].sum() / tot_p, 1),
        "pct_familias_planB": round(100 * es_b.sum() / tot_f, 1),
        "pct_familias_contingencia": round(100 * es_c.sum() / tot_f, 1),
        "distancia_promedio_km_planA": round(df.loc[es_a, "distancia_km"].mean(), 1),
        "distancia_promedio_km_planB": round(df.loc[es_b, "distancia_km"].mean(), 1) if es_b.any() else 0.0,
        "ocupacion_por_parroquia": ocup,
    }


def imprimir_metricas(m: dict):
    print("\nMÉTRICAS OPERATIVAS")
    print(f"  Familias reubicadas con vivienda (Plan A): {m['pct_familias_reubicadas_planA']}%")
    print(f"  Personas reubicadas con vivienda (Plan A): {m['pct_personas_reubicadas_planA']}%")
    print(f"  Familias en Plan B (ruta pendular):        {m['pct_familias_planB']}%")
    print(f"  Familias en contingencia asistencial:      {m['pct_familias_contingencia']}%")
    print(f"  Distancia promedio Plan A / Plan B:        "
          f"{m['distancia_promedio_km_planA']} km / {m['distancia_promedio_km_planB']} km")
    print("\n  Ocupación por parroquia receptora:")
    for _, r in m["ocupacion_por_parroquia"].sort_values("ocupacion_pct", ascending=False).iterrows():
        print(f"    {r['parroquia']:<18} {r['ocupacion_pct']:5.1f}%  ({int(r['ocupadas'])}/{int(r['capacidad_inicial'])})")


# --------------------------------------------------------------------------
# GRÁFICOS (Matplotlib)
# --------------------------------------------------------------------------
def _estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def grafico_impacto_vs_ayuda(df: pd.DataFrame, ruta: str):
    g = df.assign(dano_norm=(df["nivel_dano"] - 1) / 4).groupby("parroquia_origen").agg(
        dano=("dano_norm", "mean"), ayuda=("ayuda_recibida", "mean")).sort_values("dano")
    g["brecha"] = g["dano"] - g["ayuda"]
    peor = g["brecha"].idxmax()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = range(len(g))
    ax.barh([i + 0.2 for i in y], g["dano"], height=0.4, color="#C62828", label="Daño promedio (0-1)")
    ax.barh([i - 0.2 for i in y], g["ayuda"], height=0.4, color="#1565C0", label="Ayuda promedio (0-1)")
    ax.set_yticks(list(y)); ax.set_yticklabels(g.index)
    ax.set_xlim(0, 1); ax.set_xlabel("Valor normalizado (0.0 - 1.0)")
    ax.set_title(f"{peor} es la parroquia con mayor brecha entre daño y ayuda recibida",
                 fontsize=12, fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right"); _estilo(ax)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def grafico_ocupacion(ocup: pd.DataFrame, ruta: str):
    o = ocup.sort_values("ocupacion_pct")
    llenas = int((o["ocupacion_pct"] >= 90).sum())
    colores = ["#C62828" if v >= 90 else "#F9A825" if v >= 70 else "#2E7D32" for v in o["ocupacion_pct"]]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(o["parroquia"], o["ocupacion_pct"], color=colores)
    for i, (v, oc, cap) in enumerate(zip(o["ocupacion_pct"], o["ocupadas"], o["capacidad_inicial"])):
        ax.text(v + 1, i, f"{v:.0f}%  ({int(oc)}/{int(cap)})", va="center", fontsize=9)
    ax.axvline(100, color="black", lw=1, ls="--")
    ax.set_xlim(0, 125); ax.set_xlabel("Ocupación de cupos (% de personas)")
    ax.set_title(f"{llenas} de {len(o)} parroquias receptoras quedan al ≥90% de su capacidad; "
                 "el resto conserva holgura", fontsize=12, fontweight="bold", loc="left", wrap=True)
    _estilo(ax)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def grafico_distribucion_laboral(df: pd.DataFrame, ruta: str):
    t = pd.crosstab(df["sector_laboral"], df["tipo_asignacion"]).reindex(columns=list(COLORES), fill_value=0)
    t["total"] = t.sum(axis=1)
    t = t.sort_values("total")
    t["pct_fuera_A"] = 100 * (t["PLAN_B"] + t["CONTINGENCIA"]) / t["total"]
    sector_critico = t["pct_fuera_A"].idxmax()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    izq = pd.Series(0, index=t.index)
    for tipo, color in COLORES.items():
        ax.barh(t.index, t[tipo], left=izq, color=color, label=ETIQUETAS[tipo])
        izq += t[tipo]
    ax.set_xlabel("Número de familias")
    ax.set_title(f"'{sector_critico}' es el sector con mayor proporción de familias sin vivienda directa "
                 f"({t.loc[sector_critico, 'pct_fuera_A']:.0f}%)", fontsize=12, fontweight="bold",
                 loc="left", wrap=True)
    ax.legend(frameon=False, loc="lower right"); _estilo(ax)
    fig.tight_layout(); fig.savefig(ruta, dpi=150); plt.close(fig)


def generar_todo(datos: dict, carpeta: str = "graficos") -> dict:
    os.makedirs(carpeta, exist_ok=True)
    out = ejecutar_asignacion(datos)
    df = pd.DataFrame(out["resultados"])
    m = calcular_metricas(df, out["estado_final"])
    imprimir_metricas(m)

    rutas = [os.path.join(carpeta, n) for n in
             ("1_impacto_vs_ayuda.png", "2_balance_ocupacion.png", "3_distribucion_laboral.png")]
    grafico_impacto_vs_ayuda(df, rutas[0])
    grafico_ocupacion(m["ocupacion_por_parroquia"], rutas[1])
    grafico_distribucion_laboral(df, rutas[2])
    print("\nGráficos guardados en:", *rutas, sep="\n  ")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datos", nargs="?", default="datos_laguaira.json")
    ap.add_argument("--salida", default="graficos")
    a = ap.parse_args()
    with open(a.datos, encoding="utf-8") as f:
        datos = json.load(f)
    generar_todo(datos, a.salida)


if __name__ == "__main__":
    main()
