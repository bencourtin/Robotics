"""Foothold planning (principio 4): decidir DÓNDE apoyar el pie usando el mapa percibido.

Se parte del punto nominal (heurística de Raibert: donde estará la cadera al aterrizar + medio
recorrido del apoyo) y se evalúan candidatos en una rejilla a su alrededor. Cada candidato tiene
un costo; los imposibles se descartan:

  DESCARTAR si:  zanja/zona prohibida cerca · pendiente local > 30° · IK imposible o al límite
  COSTO = w_dist  · distancia al nominal          (no desordenar la marcha)
        + w_edge  · diferencia de alturas en 4 cm (no pisar el canto de un escalón: el pie
                                                   resbala y la tibia choca con el borde)
        + w_rough · rugosidad bajo el pie          (apoyo firme)
        + w_slope · pendiente local                (fricción: en plano inclinado resbala)
        + w_kin   · cercanía a los límites articulares (dejar recorrido para el apoyo)
        + w_stab  · falta de margen de estabilidad del polígono que quedaría
"""
from __future__ import annotations

import numpy as np

from . import kinematics as K
from .model import FOOT_R, LEG_LIMITS
from .stability import support_margin

RADIUS, STEP = 0.07, 0.01
MAX_SLOPE = 30.0
W = dict(dist=1.0, edge=3.0, rough=4.0, slope=0.002, kin=0.4, stab=2.0)
STAB_WANT = 0.06       # m: margen deseado del polígono con el pie nuevo
KIN_WANT = 0.25        # rad: holgura deseada respecto a los límites articulares

_LO = np.array([LEG_LIMITS[j][0] for j in ("hip", "knee1", "knee2")])
_HI = np.array([LEG_LIMITS[j][1] for j in ("hip", "knee1", "knee2")])
def _grid(radius, step):
    o = np.arange(-radius, radius + 1e-9, step)
    OX, OY = np.meshgrid(o, o)
    M = OX ** 2 + OY ** 2 <= radius ** 2 + 1e-12
    off = np.stack([OX[M], OY[M]], 1)
    return off[np.argsort(np.hypot(off[:, 0], off[:, 1]))]


OFFSETS = _grid(RADIUS, STEP)
OFFSETS_WIDE = _grid(0.13, 0.015)   # segunda pasada si no hay nada válido cerca (p.ej. zanja ancha)


def plan(tmap, leg, nominal, body_pos, body_R, other_feet, com, exclude=(), travel=None):
    """travel: dirección de avance del pie respecto al suelo (2D); los apoyos por DETRÁS del
    nominal cuestan el doble porque gastan recorrido de apoyo (y pueden bloquear la marcha).
Busca primero cerca del nominal y, si no hay ningún apoyo válido, en un radio mayor.
    Si tampoco: devuelve None -> la pata NO despega (nunca se apoya a ciegas en el nominal,
    que podría estar dentro de una zanja)."""
    p, info = _plan(tmap, leg, nominal, body_pos, body_R, other_feet, com, exclude, OFFSETS, travel)
    if p is None:
        p, info2 = _plan(tmap, leg, nominal, body_pos, body_R, other_feet, com, exclude, OFFSETS_WIDE, travel)
        info2["wide"] = True
        info2["rejected_near"] = info["rejected"]
        info = info2
    return p, info


def _plan(tmap, leg, nominal, body_pos, body_R, other_feet, com, exclude, offsets, travel=None):
    """Devuelve (mejor apoyo en el mundo, info). body_pos/body_R: pose prevista del cuerpo al
    aterrizar. other_feet: pies que seguirán apoyados. exclude: puntos a evitar (obstáculos
    descubiertos por los reflejos), lista de (x, y, radio)."""
    best, best_c, info = None, np.inf, {}
    n_rej = dict(forbidden=0, slope=0, kin=0, excluded=0)
    for dx, dy in offsets:
        x, y = nominal[0] + dx, nominal[1] + dy
        if tmap.is_forbidden(x, y, FOOT_R + 0.01):
            n_rej["forbidden"] += 1
            continue
        if any((x - ex) ** 2 + (y - ey) ** 2 < er ** 2 for ex, ey, er in exclude):
            n_rej["excluded"] += 1
            continue
        sl = tmap.slope_deg(x, y)
        if sl > MAX_SLOPE:
            n_rej["slope"] += 1
            continue
        z = float(tmap.h(x, y)) + FOOT_R
        p = np.array([x, y, z])
        res = K.leg_ik(leg, body_R.T @ (p - body_pos))
        if not res.ok:
            n_rej["kin"] += 1
            continue
        kin_margin = float(np.min(np.minimum(res.q - _LO, _HI - res.q)))
        stab = support_margin(com, np.vstack([other_feet, p])) if len(other_feet) >= 2 else 0.0
        dist = np.hypot(dx, dy)
        if travel is not None and dx * travel[0] + dy * travel[1] < 0:
            dist *= 2.0                       # por detrás del nominal: gasta recorrido
        c = (W["dist"] * dist + W["edge"] * tmap.edge(x, y, 0.04)
             + W["rough"] * tmap.roughness(x, y, 0.025) + W["slope"] * sl
             + W["kin"] * max(0.0, KIN_WANT - kin_margin) + W["stab"] * max(0.0, STAB_WANT - stab))
        if c < best_c:
            best, best_c = p, c
            info = dict(cost=c, dist=float(np.hypot(dx, dy)), edge=tmap.edge(x, y, 0.04), kin_margin=kin_margin, stab=stab)
    info["rejected"] = n_rej
    return best, info
