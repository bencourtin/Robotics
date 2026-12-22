"""Reflejos (principio 6): qué hacer cuando la realidad no coincide con el mapa.

Inspirados en los insectos (el insecto palo, Carausius morosus, es el modelo clásico):

  REFLEJO ELEVADOR — la pata choca con algo durante el vuelo:
     detección: la tibia toca algo, o el pie toca en la PRIMERA mitad del vuelo (todavía
                subiendo/avanzando: no puede ser el aterrizaje).
     respuesta: retraer la pata (atrás y arriba), subirla más y volver a intentarlo hacia
                delante. Tras MAX_ATTEMPTS intentos, marcar el obstáculo en el mapa y elegir
                otro apoyo (foothold planning con esa zona excluida).

  REFLEJO DE BÚSQUEDA — el pie no encuentra suelo donde el mapa decía:
     respuesta: seguir bajando hasta SEARCH_MAX; si tampoco hay suelo, volver a apoyar en el
                punto de despegue (seguro) y excluir la zona fallida.

  TROPIEZO EN APOYO — un pie apoyado desliza:
     respuesta: re-anclar el apoyo donde quedó y frenar el cuerpo un momento.
"""
from __future__ import annotations

import numpy as np

SHIN_N = 1.0            # N: contacto en la tibia
EARLY_SIGMA = 0.5       # contacto del pie antes de esta fase del vuelo = choque, no aterrizaje
RETRACT = 0.04          # m: cuánto retrocede la pata al chocar
RAISE = 0.04            # m: cuánto más alto es el nuevo intento
MAX_ATTEMPTS = 2        # intentos de pasar por encima antes de cambiar de apoyo
EXCLUDE_R = 0.06        # m: radio excluido alrededor de un obstáculo o hueco descubierto
SLIP_DIST = 0.02        # m: desplazamiento de un pie apoyado que se considera tropiezo
SLOW_TIME = 1.0         # s: tiempo de frenado tras un tropiezo
REFRACTORY = 0.15       # s: tras un reflejo, se ignoran nuevos choques mientras la pata se retrae
                        #    (sin esto, el contacto que dura varios ciclos disparaba el reflejo en
                        #    cada uno y la simulación entraba en un bucle de replanificaciones)


LIFTOFF_SIGMA = 0.15    # al despegar el pie todavía toca el suelo mientras se descarga: no es un choque
LIFTED = 0.01           # m: el pie debe haberse levantado al menos esto sobre el despegue


def collision_in_swing(sigma: float, foot_touch: float, shin_touch: float, touch_n: float,
                       foot_z: float, liftoff_z: float) -> bool:
    """¿Choque durante el vuelo? (la primera versión confundía el despegue con un choque: el
    pie sigue tocando el suelo los primeros instantes y el reflejo se disparaba en cada paso)."""
    if sigma < LIFTOFF_SIGMA:
        return False
    if shin_touch > SHIN_N:
        return True
    return sigma < EARLY_SIGMA and foot_touch > touch_n and foot_z > liftoff_z + LIFTED


def retract_point(foot, ps, pe):
    """Punto al que se retrae la pata: hacia atrás (respecto a la dirección del vuelo) y arriba."""
    d = pe[:2] - ps[:2]
    nd = np.linalg.norm(d)
    back = -d / nd * RETRACT if nd > 1e-6 else np.zeros(2)
    return np.array([foot[0] + back[0], foot[1] + back[1], foot[2] + RAISE / 2])


def mark_obstacle(tmap, x, y, top, r=0.04):
    """Escribe en el mapa percibido un obstáculo descubierto al chocar (como si el robot
    "aprendiera" su altura). Así el siguiente vuelo calcula bien la altura de paso."""
    fx, fy = (x - tmap.x0) / tmap.res, (y - tmap.y0) / tmap.res
    k = int(np.ceil(r / tmap.res))
    ny, nx = tmap.H.shape
    i0, i1 = max(int(fy) - k, 0), min(int(fy) + k + 2, ny)
    j0, j1 = max(int(fx) - k, 0), min(int(fx) + k + 2, nx)
    tmap.H[i0:i1, j0:j1] = np.maximum(tmap.H[i0:i1, j0:j1], top)
