"""
generador.py
============
Genera la base de datos híbrida del proyecto:
  * Base geográfica REAL y fija: 11 parroquias de La Guaira + matriz 11x11 de
    distancias aproximadas por carretera (km), vista como grafo ponderado.
  * Dataset sintético calibrado de familias_afectadas (demanda, ~300 registros).
  * Dataset sintético calibrado de zonas_receptoras (oferta), con escasez cruzada.

Todo es reproducible gracias a np.random.default_rng(seed).

Uso:
    python generador.py                    # 300 familias, seed 42 -> datos_laguaira.json
    python generador.py --n 500 --seed 7 --salida otro.json
"""
import argparse
import json

import numpy as np

# --------------------------------------------------------------------------
# 1. BASE GEOGRÁFICA REAL (fija)
# --------------------------------------------------------------------------
PARROQUIAS = [
    "Caraballeda", "Carayaca", "Carlos Soublette", "Caruao", "Catia La Mar",
    "El Junko", "La Guaira", "Macuto", "Maiquetía", "Naiguatá", "Urimare",
]

# Distancias aproximadas por carretera (km). Simétrica, diagonal = 0.
# Orden de filas/columnas = PARROQUIAS. Derivada de un grafo de tramos viales
# (Catia La Mar-Maiquetía-La Guaira-Macuto-Caraballeda-Naiguatá-Caruao, más
# los ramales a Carayaca y El Junko) con caminos mínimos.
TRAMOS_VIALES = [
    ("Caraballeda", "Carlos Soublette", 3),
    ("Caraballeda", "Macuto", 4),
    ("Carayaca", "Catia La Mar", 24),
    ("Carayaca", "Maiquetía", 20),
    ("Carlos Soublette", "Naiguatá", 8),
    ("Caruao", "Naiguatá", 45),
    ("Catia La Mar", "Maiquetía", 9),
    ("El Junko", "Naiguatá", 9),
    ("La Guaira", "Macuto", 6),
    ("La Guaira", "Maiquetía", 7),
    ("La Guaira", "Urimare", 4),
    ("Macuto", "Urimare", 3),
]


def construir_grafo_vial() -> dict:
    """Devuelve el grafo no dirigido de adyacencia vial {parroquia: {vecino: km}}."""
    grafo = {p: {} for p in PARROQUIAS}
    for u, v, km in TRAMOS_VIALES:
        grafo[u][v] = km
        grafo[v][u] = km
    return grafo


MATRIZ_DISTANCIAS = np.array([
    [0, 37, 3, 56, 26, 20, 10, 4, 17, 11, 7],
    [37, 0, 40, 93, 24, 57, 27, 33, 20, 48, 31],
    [3, 40, 0, 53, 29, 17, 13, 7, 20, 8, 10],
    [56, 93, 53, 0, 82, 54, 66, 60, 73, 45, 63],
    [26, 24, 29, 82, 0, 46, 16, 22, 9, 37, 20],
    [20, 57, 17, 54, 46, 0, 30, 24, 37, 9, 27],
    [10, 27, 13, 66, 16, 30, 0, 6, 7, 21, 4],
    [4, 33, 7, 60, 22, 24, 6, 0, 13, 15, 3],
    [17, 20, 20, 73, 9, 37, 7, 13, 0, 28, 11],
    [11, 48, 8, 45, 37, 9, 21, 15, 28, 0, 18],
    [7, 31, 10, 63, 20, 27, 4, 3, 11, 18, 0],
], dtype=float)

SECTORES = [
    "comercio", "pesca", "construccion", "turismo", "logistica_portuaria",
    "salud", "educacion", "agricultura", "transporte",
]

# Pesos del score de vulnerabilidad (suman 1.0): niños, mayores, médicos.
PESOS_VULNERABILIDAD = {"ninos": 0.30, "mayores": 0.30, "medicos": 0.40}


def calcular_score_vulnerabilidad(ninos: bool, mayores: bool, medicos: bool) -> float:
    """Score ponderado en [0.0, 1.0] a partir de las etiquetas de vulnerabilidad."""
    w = PESOS_VULNERABILIDAD
    return round(w["ninos"] * bool(ninos) + w["mayores"] * bool(mayores)
                 + w["medicos"] * bool(medicos), 2)


# --------------------------------------------------------------------------
# 2. PERFIL CALIBRADO POR PARROQUIA
# --------------------------------------------------------------------------
# Peso de origen de las familias, severidad media del daño (1-5) y vocación laboral.
ORIGEN = {
    #                     peso  daño_medio  sectores dominantes (peso relativo)
    "Catia La Mar":     (0.17, 4.0, {"comercio": 3, "pesca": 2, "construccion": 2, "transporte": 2}),
    "Maiquetía":        (0.13, 3.8, {"logistica_portuaria": 3, "comercio": 3, "transporte": 2, "salud": 1}),
    "La Guaira":        (0.15, 4.2, {"logistica_portuaria": 3, "comercio": 2, "pesca": 2, "turismo": 1}),
    "Urimare":          (0.08, 3.4, {"comercio": 2, "construccion": 2, "educacion": 1, "transporte": 2}),
    "Macuto":           (0.07, 3.2, {"turismo": 3, "pesca": 2, "comercio": 2}),
    "Caraballeda":      (0.10, 3.6, {"turismo": 3, "comercio": 2, "construccion": 1, "salud": 1}),
    "Carlos Soublette": (0.06, 3.0, {"turismo": 2, "educacion": 1, "comercio": 2, "construccion": 1}),
    "Naiguatá":         (0.09, 3.3, {"pesca": 3, "agricultura": 2, "turismo": 1, "educacion": 1}),
    "El Junko":         (0.04, 2.6, {"agricultura": 3, "educacion": 1, "construccion": 1}),
    "Carayaca":         (0.06, 2.8, {"agricultura": 4, "construccion": 1, "educacion": 1}),
    "Caruao":           (0.05, 2.7, {"pesca": 4, "agricultura": 2, "turismo": 1}),
}

# Oferta: (cap. base personas, abastecimiento base, vacantes totales aprox.,
#          sectores con más demanda laboral). Escasez cruzada deliberada:
#   * Maiquetía / Catia La Mar / La Guaira: muchas vacantes, poco cupo habitacional.
#   * Carayaca / Naiguatá / Caruao / El Junko: mucho cupo, pocas vacantes.
OFERTA = {
    "Maiquetía":        (55, 0.82, 90, {"logistica_portuaria": 4, "comercio": 3, "transporte": 3, "salud": 2, "construccion": 1}),
    "Catia La Mar":     (65, 0.62, 85, {"comercio": 3, "pesca": 2, "construccion": 3, "transporte": 2, "turismo": 1}),
    "La Guaira":        (80, 0.85, 80, {"logistica_portuaria": 4, "comercio": 3, "turismo": 2, "pesca": 1, "salud": 1}),
    "Urimare":          (85, 0.70, 42, {"comercio": 2, "construccion": 2, "transporte": 2, "educacion": 1}),
    "Macuto":           (75, 0.88, 40, {"turismo": 3, "comercio": 2, "pesca": 1, "salud": 1}),
    "Caraballeda":      (90, 0.78, 48, {"turismo": 4, "comercio": 2, "construccion": 1, "salud": 1}),
    "Carlos Soublette": (95, 0.72, 38, {"turismo": 2, "educacion": 1, "comercio": 2, "construccion": 1}),
    "Naiguatá":         (170, 0.55, 26, {"pesca": 3, "agricultura": 2, "turismo": 1}),
    "El Junko":         (110, 0.40, 16, {"agricultura": 3, "educacion": 1}),
    "Carayaca":         (180, 0.45, 24, {"agricultura": 4, "construccion": 1, "educacion": 1}),
    "Caruao":           (140, 0.35, 16, {"pesca": 3, "agricultura": 2, "turismo": 1}),
}


# --------------------------------------------------------------------------
# 3. GENERACIÓN DE DATASETS SINTÉTICOS
# --------------------------------------------------------------------------
def generar_familias(n: int, rng: np.random.Generator) -> list:
    """Demanda: familias_afectadas."""
    nombres = list(ORIGEN)
    pesos = np.array([ORIGEN[p][0] for p in nombres])
    pesos = pesos / pesos.sum()
    tamanos = np.arange(1, 10)
    p_tam = np.array([.07, .14, .20, .22, .16, .10, .06, .03, .02])

    familias = []
    for i in range(1, n + 1):
        origen = nombres[rng.choice(len(nombres), p=pesos)]
        dano_medio, sect = ORIGEN[origen][1], ORIGEN[origen][2]

        # Daño 1-5 con distribución centrada en el daño medio de la parroquia
        probs = np.exp(-0.9 * (np.arange(1, 6) - dano_medio) ** 2)
        nivel_dano = int(rng.choice(np.arange(1, 6), p=probs / probs.sum()))

        integrantes = int(rng.choice(tamanos, p=p_tam))
        ayuda = float(np.round(rng.beta(2, 3), 2))

        ninos = bool(integrantes >= 2 and rng.random() < 0.55)
        mayores = bool(rng.random() < 0.28)
        medicos = bool(rng.random() < 0.20)
        etiquetas = [e for e, f in (("ninos", ninos), ("mayores", mayores), ("medicos", medicos)) if f]

        s_names = list(sect)
        s_p = np.array([sect[s] for s in s_names], dtype=float)
        sector = s_names[rng.choice(len(s_names), p=s_p / s_p.sum())]

        familias.append({
            "id_familia": f"F{i:04d}",
            "parroquia_origen": origen,
            "integrantes": integrantes,
            "nivel_dano": nivel_dano,
            "ayuda_recibida": ayuda,
            "vulnerabilidad": {
                "etiquetas": etiquetas,
                "score_vulnerabilidad": calcular_score_vulnerabilidad(ninos, mayores, medicos),
            },
            "sector_laboral": sector,
        })
    return familias


def generar_zonas(rng: np.random.Generator) -> list:
    """Oferta: zonas_receptoras (con escasez cruzada vivienda vs. empleo)."""
    zonas = []
    for parroquia in PARROQUIAS:
        cap_base, abast_base, vac_total, sect = OFERTA[parroquia]
        capacidad = int(round(cap_base * rng.uniform(0.9, 1.1)))
        abast = float(np.clip(np.round(abast_base + rng.uniform(-0.03, 0.03), 2), 0.0, 1.0))
        vac_total = max(1, int(round(vac_total * rng.uniform(0.9, 1.1))))

        s_names = list(sect)
        s_p = np.array([sect[s] for s in s_names], dtype=float)
        reparto = rng.multinomial(vac_total, s_p / s_p.sum())
        vacantes = {s: 0 for s in SECTORES}  # todos los oficios presentes (acceso O(1))
        for s, v in zip(s_names, reparto):
            vacantes[s] = int(v)

        zonas.append({
            "parroquia_destino": parroquia,
            "capacidad_personas": capacidad,
            "indice_abastecimiento": abast,
            "vacantes_por_sector": vacantes,
        })
    return zonas


def generar_base_datos(n_familias: int = 300, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "metadata": {
            "descripcion": "Base híbrida: geografía real de La Guaira + datasets sintéticos calibrados",
            "evento": "Sismo del 24 de junio - La Guaira",
            "seed": seed,
            "n_familias": n_familias,
            "unidades": {"distancia": "km por carretera (aprox.)",
                         "capacidad_personas": "cupos medidos en individuos",
                         "vacantes": "1 vacante por familia (jefe/a de hogar)"},
        },
        "parroquias": PARROQUIAS,
        "sectores": SECTORES,
        "grafo_vial_km": construir_grafo_vial(),
        "matriz_distancias_km": MATRIZ_DISTANCIAS.astype(int).tolist(),
        "familias_afectadas": generar_familias(n_familias, rng),
        "zonas_receptoras": generar_zonas(rng),
    }


def cargar_base_datos(ruta: str = "datos_laguaira.json") -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Generador híbrido La Guaira")
    ap.add_argument("--n", type=int, default=300, help="número de familias (~300)")
    ap.add_argument("--seed", type=int, default=42, help="semilla reproducible")
    ap.add_argument("--salida", default="datos_laguaira.json")
    a = ap.parse_args()

    datos = generar_base_datos(a.n, a.seed)
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)

    fam, zon = datos["familias_afectadas"], datos["zonas_receptoras"]
    print(f"Generado {a.salida}  (seed={a.seed})")
    print(f"  Familias: {len(fam)} | personas afectadas: {sum(f['integrantes'] for f in fam)}")
    print(f"  Cupos totales (personas): {sum(z['capacidad_personas'] for z in zon)} "
          f"| vacantes totales: {sum(sum(z['vacantes_por_sector'].values()) for z in zon)}")
    print("\n  Parroquia           cupos  abast.  vacantes")
    for z in zon:
        print(f"  {z['parroquia_destino']:<18} {z['capacidad_personas']:>5}  "
              f"{z['indice_abastecimiento']:.2f}   {sum(z['vacantes_por_sector'].values()):>4}")


if __name__ == "__main__":
    main()
