"""¿Cuál es el límite FÍSICO del robot? (independiente del controlador o de la política)

Para un perfil de terreno H(x) se busca si EXISTE alguna forma cuasiestática de cruzarlo:
  - postura del cuerpo = (avance x, altura z, cabeceo θ), en una rejilla;
  - en cada postura, el conjunto de apoyos posibles de cada pata: punto del suelo permitido, con IK
    dentro de límites, torque de rodillas < 70 % del bloqueo cargando 1/3 del peso, y tibia sin
    atravesar el terreno;
  - la postura vale si el torso no toca y, al levantar cualquier pata, el CoM queda dentro del
    polígono de las otras 5 con 2 cm de margen;
  - se pasa de una postura a la siguiente si TODAS las patas pueden mantener el mismo apoyo en ambas
    (los pies no se mueven mientras el cuerpo avanza); entre posturas, cada pata puede dar pasos.
Búsqueda en anchura de un lado al otro. Si no hay camino, es imposible para este cuerpo.

Es una cota OPTIMISTA: supone apoyos perfectos y movimiento lento, avance recto y perpendicular
al obstáculo, y no modela la dinámica ni la fricción de los bordes (la fricción se trata aparte).

Uso: python -m robot_learning.crab.physical_limits zanja|escalon+|escalon-|escalera|pendiente|cresta
"""
import sys

import numpy as np

from .kinematics import leg_base, leg_fk
from .model import COXA, FEMUR, FOOT_R, LEG_LIMITS, LEG_R, STAND, TIBIA, TORSO
from .stability import stability_margin

DX = 0.01
WX = np.arange(-1.6, 1.6, DX)                          # puntos de apoyo posibles (mundo)
DY = np.array([-0.04, 0.0, 0.04])                      # separación lateral respecto a la nominal
LEGS3 = ["L0", "L1", "L2"]                             # avance recto: el lado derecho es simétrico
NOM = np.array([leg_fk(n, STAND) for n in LEGS3])
COM = np.array([0.057, 0.0, -0.002])                   # medido en check_physics
WEIGHT, TAU_MAX = 81.0, 7.0
LO, HI = (np.array([LEG_LIMITS[j][k] for j in ("hip", "knee1", "knee2")]) for k in (0, 1))
DZ = np.arange(0.07, 0.32, 0.015)                      # altura del torso sobre el terreno medio
TH = np.radians(np.arange(-35, 36, 5))                 # cabeceo (+ = morro abajo)
Zg, Tg = (a.ravel() for a in np.meshgrid(DZ, TH, indexing="ij"))


def poses_at(bx, H, allowed):
    """(posturas válidas, apoyos posibles por pata [postura, pata, punto·y])."""
    hx = lambda x: np.interp(x, WX, H)
    base = hx(bx + np.linspace(-0.3, 0.3, 13)).mean()
    z, c, s = base + Zg, np.cos(Tg), np.sin(Tg)        # cuerpo->mundo: x = c·X + s·Z, z = -s·X + c·Z
    P = len(z)
    S = np.zeros((P, 3, len(WX), len(DY)), bool)
    for l, n in enumerate(LEGS3):
        b, yaw = leg_base(n)
        idx = np.where((np.abs(WX - (bx + NOM[l, 0])) < 0.26) & allowed)[0]
        fx, fz = WX[idx][None, :, None], (H[idx] + FOOT_R)[None, :, None]
        X, Zr = fx - bx, fz - z[:, None, None]
        px = c[:, None, None] * X - s[:, None, None] * Zr - b[0]          # pie en el marco del torso
        pz = s[:, None, None] * X + c[:, None, None] * Zr - b[2]
        py = (NOM[l, 1] + DY)[None, None, :] - b[1]
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        lx, ly = cy * px - sy * py, sy * px + cy * py
        q1 = np.arctan2(ly, lx)
        r, h = np.hypot(lx, ly) - COXA, np.broadcast_to(-pz, lx.shape)
        cb = (r * r + h * h - FEMUR**2 - TIBIA**2) / (2 * FEMUR * TIBIA)
        q3 = np.arccos(np.clip(cb, -1, 1))
        q2 = np.arctan2(h, r) - np.arctan2(TIBIA * np.sin(q3), FEMUR + TIBIA * np.cos(q3))
        ok = np.abs(cb) <= 1
        for q, lo, hi in zip((q1, q2, q3), LO, HI):
            ok &= (q >= lo) & (q <= hi)
        # Torque: fuerza vertical × brazo horizontal hasta cada rodilla.
        rk = FEMUR * np.cos(q2)
        ok &= np.maximum(np.abs(r), np.abs(r - rk)) * WEIGHT / 3 < TAU_MAX
        # La tibia no atraviesa el terreno: puntos entre la rodilla y el pie, en el mundo.
        cw, sw = np.cos(yaw + q1), np.sin(yaw + q1)
        kx, kz = b[0] + (COXA + rk) * cw, b[2] - FEMUR * np.sin(q2)
        wx, wz = bx + c[:, None, None] * kx + s[:, None, None] * kz, z[:, None, None] - s[:, None, None] * kx + c[:, None, None] * kz
        for t in (0.0, 0.3, 0.6, 0.85):
            ok &= (1 - t) * wz + t * fz > hx((1 - t) * wx + t * fx) + LEG_R * (1.2 if t < 0.8 else 0.6)
        S[:, l, idx] = ok
    good = S.any((2, 3)).all(1)
    # Torso (caja) por encima del terreno, con 1 cm de holgura.
    for u in np.linspace(-1, 1, 9):
        X, Zb = u * TORSO[0], -TORSO[2]
        good &= z - s * X + c * Zb > hx(bx + c * X + s * Zb) + 0.01
    # Equilibrio al levantar cualquier pata: delantera lo más adelante, trasera lo más atrás.
    cx = bx + c * COM[0] + s * COM[2]
    for p in np.where(good)[0]:
        col = S[p].any(2)
        f = [WX[np.where(col[0])[0][-1]], WX[np.where(col[1])[0]][np.argmin(np.abs(WX[np.where(col[1])[0]] - bx))], WX[np.where(col[2])[0][0]]]
        F = np.array([[f[l], sg * NOM[l, 1]] for sg in (1, -1) for l in range(3)])
        good[p] = min(stability_margin((cx[p], 0.0), np.delete(F, k, 0)) for k in range(3)) > 0.02
    S = S[good].reshape(int(good.sum()), 3, len(WX) * len(DY))
    return S


def crossable(H, allowed, x0=-0.55, x1=0.55, step=0.02):
    prev = None
    for bx in np.arange(x0, x1 + 1e-9, step):
        S = poses_at(bx, H, allowed).astype(np.float32)
        if len(S) == 0:
            return False, bx
        link = lambda A, B: np.logical_and.reduce([(A[:, l] @ B[:, l].T) > 0 for l in range(3)])
        reach = np.ones(len(S), bool) if prev is None else link(prev, S).any(0)
        same = link(S, S)
        while True:                                     # cambiar de postura sin avanzar
            new = reach | (same[reach].any(0) if reach.any() else reach)
            if (new == reach).all():
                break
            reach = new
        if not reach.any():
            return False, bx
        prev = S[reach]
    return True, None


def profile(kind, v):
    H, ok = np.zeros_like(WX), np.ones(len(WX), bool)
    if kind == "zanja":                                 # v = ancho; el centro del pie no cae dentro
        m = np.abs(WX) < v / 2
        H[m], ok = -0.15, ~m
    elif kind == "escalon+":
        H[WX > 0] = v
    elif kind == "escalon-":
        H[WX > 0] = -v
    elif kind == "escalera":                            # huella de 30 cm, sin fin
        H = v * np.floor(WX / 0.30 + 1e-9)
    elif kind == "cresta":                              # valla de 6 cm de grosor
        H[np.abs(WX) < 0.03] = v
        ok = np.abs(WX) > 0.03 + FOOT_R                 # sin pisar encima (o pasarla por encima)
    elif kind == "pendiente":
        H = np.tan(np.radians(v)) * WX
    if "escal" in kind:                                 # no apoyar justo en el canto
        ok &= ~(np.abs(np.roll(H, 1) - np.roll(H, -1)) > 1e-6)
    return H, ok


RANGE = {"zanja": (0.04, 0.40, 0.01, "cm", 100), "escalon+": (0.04, 0.30, 0.01, "cm", 100), "escalon-": (0.04, 0.30, 0.01, "cm", 100),
         "escalera": (0.03, 0.25, 0.01, "cm", 100), "cresta": (0.03, 0.30, 0.01, "cm", 100), "pendiente": (10, 60, 2.5, "°", 1)}


def main():
    kind = sys.argv[1]
    lo, hi, tol, unit, k = RANGE[kind]
    if not crossable(*profile(kind, 0.0))[0]:
        print(f"{kind}: ERROR, no cruza ni el terreno plano (revisar el modelo)")
        return
    span = dict(x0=-0.2, x1=0.4) if kind in ("escalera", "pendiente") else {}
    a, b = lo, hi
    if not crossable(*profile(kind, lo), **span)[0]:
        print(f"{kind}: ni siquiera {lo*k:.0f} {unit}")
        return
    top, why = crossable(*profile(kind, hi), **span)
    if top:
        print(f"{kind}: más de {hi*k:.0f} {unit}")
        return
    while b - a > tol:                                  # bisección
        m = (a + b) / 2
        ok, where = crossable(*profile(kind, m), **span)
        a, b, why = (m, b, why) if ok else (a, m, where)
    print(f"{kind:<10} límite entre {a*k:.1f} y {b*k:.1f} {unit} (se bloquea con el cuerpo en x = {why:+.2f} m)")


if __name__ == "__main__":
    main()
