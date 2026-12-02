"""
rutas_contingencia.py
=====================
Módulo de apoyo para casos en CONTINGENCIA (el ~3% sin Plan A ni Plan B):
  1. Diagnóstico explícito del motivo por el que no hubo asignación directa.
  2. Rutas reales por tramos (Dijkstra sobre el grafo vial) con puntos
     intermedios de apoyo (abastecimiento en tránsito) y tiempos estimados.
  3. Opciones accionables con compensaciones claras (seguridad vs. techo/empleo
     con alerta de brecha) para que el coordinador o la familia decidan.
"""
import heapq

UMBRAL_APOYO_PRINCIPAL = 0.70
UMBRAL_APOYO_BASICO = 0.50
VEL_CAMINATA_KMH = 4.5
VEL_VEHICULO_KMH = 35.0


def _dijkstra_desde(origen: str, grafo_vial: dict) -> dict:
    """Calcula caminos mínimos desde `origen` hacia todas las parroquias."""
    dist = {p: float("inf") for p in grafo_vial}
    prev = {p: None for p in grafo_vial}
    dist[origen] = 0.0
    cola = [(0.0, origen)]

    while cola:
        d, u = heapq.heappop(cola)
        if d > dist[u]:
            continue
        for v, km in sorted(grafo_vial[u].items()):
            nd = d + float(km)
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(cola, (nd, v))

    rutas = {}
    for dest in grafo_vial:
        if dist[dest] == float("inf"):
            continue
        camino = []
        cur = dest
        while cur is not None:
            camino.append(cur)
            cur = prev[cur]
        camino.reverse()
        rutas[dest] = (dist[dest], camino)
    return rutas


def calcular_todas_rutas(grafo_vial: dict) -> dict:
    """Precalcula caminos mínimos por tramos para todos los pares origen->destino."""
    return {origen: _dijkstra_desde(origen, grafo_vial) for origen in grafo_vial}


def _identificar_puntos_apoyo(camino: list, grafo_vial: dict, estado: dict) -> list:
    """Identifica paradas intermedias del recorrido con abastecimiento útil."""
    if len(camino) <= 2:
        return []

    acumulada = 0.0
    intermedios = []
    for i in range(1, len(camino) - 1):
        acumulada += float(grafo_vial[camino[i - 1]][camino[i]])
        p = camino[i]
        abast = estado[p]["abastecimiento"]
        if abast >= UMBRAL_APOYO_PRINCIPAL:
            nivel = "principal"
        elif abast >= UMBRAL_APOYO_BASICO:
            nivel = "basico"
        else:
            continue
        intermedios.append({
            "parroquia": p,
            "distancia_desde_origen_km": round(acumulada, 1),
            "abastecimiento": round(abast, 2),
            "nivel_apoyo": nivel,
        })

    principales = [s for s in intermedios if s["nivel_apoyo"] == "principal"]
    return principales if principales else intermedios


def ruta_con_escalas(origen: str, destino: str, grafo_vial: dict, estado: dict,
                     rutas_cache: dict = None) -> dict:
    """
    Devuelve la ruta real por tramos desde `origen` hasta `destino`, junto con
    puntos intermedios de apoyo y tiempos estimados a pie / en vehículo.
    """
    if rutas_cache and origen in rutas_cache and destino in rutas_cache[origen]:
        dist_total, camino = rutas_cache[origen][destino]
    else:
        rutas_origen = _dijkstra_desde(origen, grafo_vial)
        dist_total, camino = rutas_origen[destino]

    tramos = [
        {"desde": camino[i], "hasta": camino[i + 1],
         "km": float(grafo_vial[camino[i]][camino[i + 1]])}
        for i in range(len(camino) - 1)
    ]
    return {
        "parroquias": list(camino),
        "tramos": tramos,
        "distancia_km": round(dist_total, 1),
        "tiempo_caminata_min": int(round(dist_total / VEL_CAMINATA_KMH * 60)),
        "tiempo_vehiculo_min": int(round(dist_total / VEL_VEHICULO_KMH * 60)),
        "puntos_apoyo_intermedios": _identificar_puntos_apoyo(camino, grafo_vial, estado),
    }


def diagnosticar_contingencia(familia: dict, estado: dict, parroquias: list, umbral: float) -> dict:
    """Explica de forma explícita por qué una familia no entró en Plan A ni Plan B."""
    integrantes = familia["integrantes"]
    sector = familia["sector_laboral"]

    cupo_empleo_bajo_abast = []
    cupo_sin_empleo = []
    cupos_libres_totales = 0

    for p in parroquias:
        z = estado[p]
        cupos_libres_totales += z["capacidad"]
        tiene_cupo = z["capacidad"] >= integrantes
        tiene_vac = z["vacantes"].get(sector, 0) >= 1
        cumple_abast = z["abastecimiento"] >= umbral

        if tiene_cupo and tiene_vac and not cumple_abast:
            cupo_empleo_bajo_abast.append((p, z["abastecimiento"]))
        elif tiene_cupo and not tiene_vac:
            cupo_sin_empleo.append((p, z["abastecimiento"]))

    if cupo_empleo_bajo_abast:
        nombres = ", ".join(p for p, _ in cupo_empleo_bajo_abast)
        ab_min = min(a for _, a in cupo_empleo_bajo_abast)
        ab_max = max(a for _, a in cupo_empleo_bajo_abast)
        return {
            "codigo": "cupos_bloqueados_por_abastecimiento",
            "cupos_libres_totales": cupos_libres_totales,
            "parroquias_bloqueadas_abast": [p for p, _ in cupo_empleo_bajo_abast],
            "detalle": (
                f"Hay cupo y vacantes en '{sector}' en {nombres}, pero su abastecimiento "
                f"({ab_min:.2f}-{ab_max:.2f}) es menor al exigido ({umbral:.2f}) por la "
                f"vulnerabilidad familiar; las zonas con abastecimiento >= {umbral:.2f} "
                f"ya agotaron sus cupos y vacantes en '{sector}'."
            ),
        }

    if cupo_sin_empleo:
        nombres = ", ".join(p for p, _ in cupo_sin_empleo)
        return {
            "codigo": "cupos_sin_vacante_en_sector",
            "cupos_libres_totales": cupos_libres_totales,
            "parroquias_bloqueadas_abast": [p for p, a in cupo_sin_empleo if a < umbral],
            "detalle": (
                f"Aún quedan {cupos_libres_totales} cupos en {nombres}, pero sin vacantes "
                f"activas en '{sector}' (y las zonas con abastecimiento >= {umbral:.2f} "
                f"ya agotaron sus cupos y empleo en ese sector)."
            ),
        }

    return {
        "codigo": "saturacion_cupos_y_vacantes",
        "cupos_libres_totales": cupos_libres_totales,
        "parroquias_bloqueadas_abast": [],
        "detalle": (
            f"No quedan cupos suficientes ({integrantes} personas) ni vacantes en '{sector}' "
            f"en las zonas con abastecimiento >= {umbral:.2f}."
        ),
    }


def _armar_opcion(parroquia: str, enfoque: str, familia: dict, estado: dict,
                  matriz, idx_parroquia: dict, grafo_vial: dict, umbral: float,
                  pros: str, advertencia: str, rutas_cache: dict = None) -> dict:
    o = idx_parroquia[familia["parroquia_origen"]]
    z = estado[parroquia]
    sector = familia["sector_laboral"]
    abast = z["abastecimiento"]
    ruta = ruta_con_escalas(familia["parroquia_origen"], parroquia, grafo_vial, estado, rutas_cache)
    return {
        "enfoque": enfoque,
        "parroquia": parroquia,
        "distancia_km": float(matriz[o, idx_parroquia[parroquia]]),
        "cupo_restante_personas": z["capacidad"],
        "cupo_tras_asignar": z["capacidad"] - familia["integrantes"],
        "abastecimiento": round(abast, 2),
        "umbral_requerido": round(umbral, 2),
        "brecha_abastecimiento": round(max(0.0, umbral - abast), 2),
        "vacantes_sector": z["vacantes"].get(sector, 0),
        "pros": pros,
        "advertencia": advertencia,
        "ruta_tramos": ruta,
        "puntos_apoyo_intermedios": ruta["puntos_apoyo_intermedios"],
    }


def generar_opciones_contingencia(familia: dict, estado: dict, matriz, idx_parroquia: dict,
                                  parroquias: list, grafo_vial: dict, umbral: float,
                                  top: int = 3, rutas_cache: dict = None) -> list:
    """
    Construye hasta `top` opciones comparables para que la familia o el coordinador
    puedan decidir en lugar de quedar sin alternativa operativa.
    """
    o = idx_parroquia[familia["parroquia_origen"]]
    integrantes = familia["integrantes"]
    sector = familia["sector_laboral"]
    por_dist = sorted(parroquias, key=lambda p: (matriz[o, idx_parroquia[p]], p))

    opciones = []
    usadas = set()

    def agregar(p: str, enfoque: str, pros: str, advertencia: str):
        if p in usadas or len(opciones) >= top:
            return
        usadas.add(p)
        opciones.append(_armar_opcion(
            p, enfoque, familia, estado, matriz, idx_parroquia, grafo_vial,
            umbral, pros, advertencia, rutas_cache
        ))

    # 1) Opción prioritaria en abastecimiento seguro (asistencial)
    seguras = [p for p in por_dist if estado[p]["abastecimiento"] >= umbral]
    if seguras:
        p0 = seguras[0]
        agregar(
            p0,
            "Prioridad Abastecimiento (Asistencial)",
            f"Cumple abastecimiento seguro ({estado[p0]['abastecimiento']:.2f} >= {umbral:.2f}) y es la zona segura más cercana.",
            "Sin cupo habitacional directo ni vacante laboral en su sector; requiere resguardo temporal o traslado pendular.",
        )
    else:
        p0 = max(por_dist, key=lambda p: (estado[p]["abastecimiento"], -matriz[o, idx_parroquia[p]]))
        agregar(
            p0,
            "Mayor Abastecimiento Disponible",
            f"Ofrece el mayor índice de abastecimiento disponible ({estado[p0]['abastecimiento']:.2f}).",
            f"Aún por debajo del umbral recomendado ({umbral:.2f}) y sin garantía de vivienda/empleo.",
        )

    # 2) Opción con vivienda + empleo advirtiendo brecha de abastecimiento
    vivienda_empleo = [
        p for p in por_dist
        if estado[p]["capacidad"] >= integrantes and estado[p]["vacantes"].get(sector, 0) >= 1
    ]
    for p in vivienda_empleo:
        z = estado[p]
        brecha = umbral - z["abastecimiento"]
        agregar(
            p,
            "Vivienda + Empleo (con brecha de abastecimiento)",
            f"Tiene cupo para {integrantes} personas ({z['capacidad']} libres) y {z['vacantes'][sector]} vacante(s) en '{sector}'.",
            f"Abastecimiento de {z['abastecimiento']:.2f} vs {umbral:.2f} exigido (brecha -{brecha:.2f}); requiere llevar insumos o apoyo en ruta.",
        )
        if len(opciones) >= 2:
            break

    # 3) Opción con vivienda (sin vacante) o con empleo pendular (sin vivienda)
    solo_vivienda = [p for p in por_dist if estado[p]["capacidad"] >= integrantes]
    for p in solo_vivienda:
        z = estado[p]
        brecha = max(0.0, umbral - z["abastecimiento"])
        adv = f"Sin vacantes en '{sector}'."
        if brecha > 0:
            adv += f" Abastecimiento {z['abastecimiento']:.2f} (brecha -{brecha:.2f} respecto a {umbral:.2f})."
        agregar(
            p,
            "Solo Vivienda Disponible",
            f"Dispone de {z['capacidad']} cupos habitacionales.",
            adv,
        )

    solo_empleo = [p for p in por_dist if estado[p]["vacantes"].get(sector, 0) >= 1]
    for p in solo_empleo:
        z = estado[p]
        brecha = max(0.0, umbral - z["abastecimiento"])
        agregar(
            p,
            "Ruta Pendular de Empleo (sin vivienda)",
            f"Conserva {z['vacantes'][sector]} vacante(s) en '{sector}'.",
            f"Sin cupo habitacional y abastecimiento {z['abastecimiento']:.2f} (brecha -{brecha:.2f}).",
        )

    # 4) Completar hasta `top` con alternativas seguras adicionales
    for p in seguras[1:]:
        agregar(
            p,
            "Alternativa Asistencial Segura",
            f"Cumple abastecimiento seguro ({estado[p]['abastecimiento']:.2f} >= {umbral:.2f}).",
            "Sin cupo habitacional ni vacante en su sector; útil como punto de asistencia alternativo.",
        )

    return opciones


def construir_guia_decision(familia: dict, estado: dict, matriz, idx_parroquia: dict,
                            parroquias: list, grafo_vial: dict, umbral: float,
                            top: int = 3, rutas_cache: dict = None) -> dict:
    """Empaqueta el diagnóstico explícito y las opciones accionables de contingencia."""
    diag = diagnosticar_contingencia(familia, estado, parroquias, umbral)
    opciones = generar_opciones_contingencia(
        familia, estado, matriz, idx_parroquia, parroquias, grafo_vial,
        umbral, top=top, rutas_cache=rutas_cache,
    )
    return {"diagnostico": diag, "opciones": opciones}
