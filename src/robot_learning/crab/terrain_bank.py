"""Banco de terrenos para entrenar en GPU: un único heightmap grande dividido en parcelas.

Todos los mundos de MuJoCo Warp comparten el modelo, así que comparten el heightmap. Truco (el de
legged_gym): un mapa con MUCHAS parcelas y cada robot aparece en una distinta. No se estorban
porque cada uno vive en su propio mundo.

  filas    = nivel de dificultad (0 fácil ... 9 al límite físico o más allá)
  columnas = tipo de terreno

Cada parcela es CONCÉNTRICA: plataforma plana en el centro (donde aparece el robot) y el terreno
alrededor. Así sirve para salir en cualquier dirección. Los bordes quedan a altura 0 para
que las parcelas encajen.

TRAIN y HELDOUT no comparten tipos: HELDOUT es el examen de generalización.
"""
from __future__ import annotations

import numpy as np

RES = 0.02
TILE = 4.0            # m de lado
FLAT = 0.45           # m: semilado de la plataforma central
LEVELS = 10
DEPTH = 0.15          # m: profundidad de las zanjas

TRAIN = ["irregular", "irregular", "pendiente+", "pendiente-", "escalera+", "escalera-",
         "zanjas", "bloques", "pendiente rugosa", "mezcla"]
# Ronda 3: mucha más VARIEDAD (endurecer los mismos tipos no mejoró la generalización). Ninguno copia
# a los del examen: sin ondas, rejillas de baldosas, zanjas giradas, huecos cruzados ni vallas finas.
TRAIN3 = list(dict.fromkeys(TRAIN)) + [
    "rocas", "crateres", "baches", "terrazas", "facetas", "bloques girados", "mesetas", "escalera variable",
    "zanjas variables", "rampa y baches", "rampa y rocas", "compuesto", "compuesto"]
SIMPLE = ["irregular", "bloques", "rocas", "crateres", "baches", "terrazas", "facetas", "bloques girados", "zanjas variables"]
HELDOUT = ["ondas", "baldosas", "zanjas diagonales", "pilares", "crestas"]


def _noise(rng, n, wl):
    """Ruido suave de longitud de onda wl (m), en [-1, 1]."""
    k = int(np.ceil(n * RES / wl)) + 2
    G = rng.normal(size=(k, k))
    f = np.arange(n) * RES / wl
    i = f.astype(int)
    t = f - i
    t = t * t * (3 - 2 * t)
    A = G[i][:, i] * (1 - t)[None] + G[i][:, i + 1] * t[None]
    B = G[i + 1][:, i] * (1 - t)[None] + G[i + 1][:, i + 1] * t[None]
    N = A * (1 - t)[:, None] + B * t[:, None]
    return N / np.abs(N).max()


def _rough(rng, n, amp):
    N = sum(w * _noise(rng, n, wl) for wl, w in ((0.8, 1.0), (0.4, 0.6), (0.2, 0.35), (0.1, 0.15)))
    return amp * N / np.abs(N).max()


def _tile(kind, lv, rng, FLAT=FLAT):
    """(alturas, zanjas) de una parcela; lv en [0, 1]."""
    n = int(round(TILE / RES))
    c = (np.arange(n) + 0.5) * RES - TILE / 2
    X, Y = np.meshgrid(c, c)
    D = np.maximum(np.abs(X), np.abs(Y)) - FLAT        # distancia a la plataforma (cuadrada)
    edge = TILE / 2 - np.maximum(np.abs(X), np.abs(Y))  # distancia al borde de la parcela
    H, F = np.zeros((n, n)), np.zeros((n, n), bool)
    L = TILE / 2 - FLAT
    fade = np.clip(D / 0.2, 0, 1) * np.clip(edge / 0.1, 0, 1)
    out = D > 0

    def slope(deg):
        return np.tan(np.radians(deg)) * np.clip(L - np.clip(D, 0, None), 0, L)

    def trench(coord, width, gap):
        m = out & (edge > 0.05) & (np.mod(coord, gap) < width)
        F[m] = True
        H[m] -= DEPTH

    if kind == "irregular":
        H = _rough(rng, n, 0.01 + 0.07 * lv) * fade
    elif kind in ("pendiente+", "pendiente-"):
        H = slope(min(5 + 25 * lv, 36)) * (1 if kind[-1] == "+" else -1)
    elif kind in ("escalera+", "escalera-"):
        run, rise = rng.uniform(0.25, 0.45), 0.02 + 0.09 * lv
        k = np.floor(np.clip(L - np.clip(D, 0, None), 0, L) / run)
        H = rise * k * (1 if kind[-1] == "+" else -1)
    elif kind == "zanjas":
        trench(D - 0.15, 0.03 + 0.09 * lv, rng.uniform(0.35, 0.6))
    elif kind == "bloques":
        for _ in range(int(40 + 60 * lv)):
            x, y = rng.uniform(-1.9, 1.9, 2)
            sx, sy = rng.uniform(0.03, 0.15, 2)
            m = (np.abs(X - x) < sx) & (np.abs(Y - y) < sy) & out
            H[m] = np.maximum(H[m], rng.uniform(0.4, 1.0) * (0.02 + 0.09 * lv))
    elif kind == "pendiente rugosa":
        H = slope(4 + 18 * lv) * rng.choice([-1, 1]) + _rough(rng, n, 0.01 + 0.04 * lv) * fade
    elif kind == "mezcla":
        run = rng.uniform(0.3, 0.5)
        H = (0.015 + 0.05 * lv) * np.floor(np.clip(L - np.clip(D, 0, None), 0, L) / run) * rng.choice([-1, 1])
        H = H + _rough(rng, n, 0.005 + 0.02 * lv) * fade
        trench(D - 0.25, 0.03 + 0.05 * lv, rng.uniform(0.7, 1.0))
    # --------------------------------------------------- ronda 3
    elif kind in ("rocas", "rampa y rocas"):             # medias esferas aplastadas de muchos tamaños
        for _ in range(int(60 + 90 * lv)):
            x, y = rng.uniform(-1.95, 1.95, 2)
            r, h = rng.uniform(0.04, 0.22), rng.uniform(0.3, 1.0) * (0.02 + 0.08 * lv)
            q = 1 - ((X - x) ** 2 + (Y - y) ** 2) / r**2
            H = np.maximum(H, h * np.sqrt(np.clip(q, 0, 1)))
        H = H * fade + (slope(3 + 14 * lv) * rng.choice([-1, 1]) if "rampa" in kind else 0)
    elif kind == "crateres":                             # hoyos redondos con borde levantado
        for _ in range(int(12 + 14 * lv)):
            x, y = rng.uniform(-1.8, 1.8, 2)
            r, h = rng.uniform(0.12, 0.45), rng.uniform(0.4, 1.0) * (0.02 + 0.08 * lv)
            d = np.hypot(X - x, Y - y) / r
            H += h * (0.6 * np.exp(-((d - 1) / 0.25) ** 2) - np.clip(1 - d**2, 0, 1)) * fade
    elif kind in ("baches", "rampa y baches"):           # agujeros profundos sueltos, de tamaño al azar
        base = slope(3 + 14 * lv) * rng.choice([-1, 1]) if "rampa" in kind else 0
        m = np.zeros_like(F)
        for _ in range(int(25 + 45 * lv)):
            x, y = rng.uniform(-1.85, 1.85, 2)
            a, b = rng.uniform(0.02, 0.03 + 0.05 * lv, 2)
            m |= (np.abs(X - x) < a) & (np.abs(Y - y) < b) if rng.random() < 0.5 else ((X - x) / a) ** 2 + ((Y - y) / b) ** 2 < 1.2
        F = m & out & (edge > 0.05)
        H = H + base - DEPTH * F
    elif kind == "terrazas":                             # curvas de nivel: escalones de borde irregular
        q = 0.02 + 0.06 * lv
        H = q * np.round(_noise(rng, n, rng.uniform(0.5, 1.0)) * rng.uniform(1.5, 2.8)) * out * (edge > 0.05)
    elif kind == "facetas":                              # placas planas inclinadas al azar (Voronoi)
        k = int(rng.integers(30, 80))
        px, py = rng.uniform(-2, 2, (2, k))
        i = np.argmin((X[..., None] - px) ** 2 + (Y[..., None] - py) ** 2, -1)
        gx, gy = np.tan(np.radians(4 + 16 * lv)) * rng.uniform(-1, 1, (2, k))
        H = (gx[i] * (X - px[i]) + gy[i] * (Y - py[i]) + rng.uniform(-1, 1, k)[i] * 0.03 * lv) * fade
    elif kind in ("bloques girados", "mesetas"):
        big = kind == "mesetas"
        for _ in range(int(14 + 8 * lv) if big else int(35 + 55 * lv)):
            x, y, th = *rng.uniform(-1.9, 1.9, 2), rng.uniform(0, np.pi)
            a, b = rng.uniform(0.2, 0.5, 2) if big else rng.uniform(0.05, 0.18, 2)
            u, v = (X - x) * np.cos(th) + (Y - y) * np.sin(th), -(X - x) * np.sin(th) + (Y - y) * np.cos(th)
            m = (np.abs(u) < a) & (np.abs(v) < b) & out & (edge > 0.05)
            H[m] = np.maximum(H[m], rng.uniform(0.3, 1.0) * (0.02 + 0.08 * lv))
    elif kind == "escalera variable":                    # cada peldaño distinto; sube y baja
        d, h = 0.0, 0.0
        while d < L:
            H[(D > d)] = h
            d += rng.uniform(0.18, 0.5)
            h += rng.uniform(0.3, 1.0) * (0.02 + 0.09 * lv) * rng.choice([-1, 1])
        H = H * (edge > 0.05)
    elif kind == "zanjas variables":                     # cada zanja con ancho, separación y fondo propios
        d = rng.uniform(0.1, 0.3)
        while d < L - 0.1:
            w = rng.uniform(0.02, 0.03 + 0.09 * lv)
            m = (D > d) & (D < d + w) & (edge > 0.05)
            F |= m
            H[m] = -rng.uniform(0.06, DEPTH)
            d += w + rng.uniform(0.2, 0.7)
    elif kind == "compuesto":                            # dos terrenos simples sumados, algo más suaves
        a, b = rng.choice(SIMPLE, 2, replace=False)
        (Ha, Fa), (Hb, Fb) = _tile(a, 0.7 * lv, rng, FLAT), _tile(b, 0.7 * lv, rng, FLAT)
        H, F = Ha + Hb, Fa | Fb
    # --------------------------------------------------- tipos RESERVADOS para el examen
    elif kind == "ondas":
        wl, th = rng.uniform(0.35, 0.9), rng.uniform(0, np.pi)
        H = (0.01 + 0.05 * lv) * np.sin(2 * np.pi * (X * np.cos(th) + Y * np.sin(th)) / wl) * fade
    elif kind == "baldosas":
        k = int(rng.integers(6, 11))
        G = rng.uniform(0, 0.02 + 0.08 * lv, (n // k + 1, n // k + 1))
        H = np.kron(G, np.ones((k, k)))[:n, :n] * out * (edge > 0.05)
    elif kind == "zanjas diagonales":
        th = rng.uniform(np.pi / 6, np.pi / 3)
        trench(X * np.cos(th) + Y * np.sin(th), 0.03 + 0.07 * lv, rng.uniform(0.4, 0.6))
    elif kind == "pilares":                              # columnas separadas por huecos cruzados
        p, w = rng.uniform(0.22, 0.32), 0.02 + 0.06 * lv
        m = out & (edge > 0.05) & ((np.mod(X, p) < w) | (np.mod(Y, p) < w))
        F[m] = True
        H[m] -= DEPTH
    elif kind == "crestas":                              # vallas bajas y finas que hay que pasar
        th = rng.uniform(0, np.pi)
        m = out & (np.mod(X * np.cos(th) + Y * np.sin(th), rng.uniform(0.4, 0.6)) < 0.06)
        H[m] = 0.02 + 0.07 * lv
    return H, F


class Bank:
    """Mapa [filas=nivel (x), columnas=tipo (y)]. Las alturas están en el mundo, en metros."""

    def __init__(self, kinds=TRAIN, seed=0, variants=1, levels=range(LEVELS), hard=1.0, zrange=None, scale=1.0, flat=FLAT):
        """hard: dificultad del nivel 9 (1.0 = ronda 1: zanja 12 cm, escalón 11 cm; 1.6: 17 y 16 cm)."""
        self.flat = flat                # semilado de la plataforma de salida (m, antes de escalar)
        self.scale, self.res, self.tile = scale, RES * scale, TILE * scale   # robot más chico, terreno más chico
        self.zrange = zrange            # (mín, máx) fijo: permite cambiar el mapa sin rehacer el modelo
        self.kinds = [k for k in kinds for _ in range(variants)]
        rng = np.random.default_rng(seed)
        rows = []
        for l in levels:
            t = [_tile(k, hard * l / (LEVELS - 1), rng, flat) for k in self.kinds]
            rows.append((np.concatenate([a for a, _ in t], 0), np.concatenate([b for _, b in t], 0)))
        self.H = np.concatenate([a for a, _ in rows], 1).astype(np.float32) * np.float32(scale)      # [y, x]
        self.F = np.concatenate([b for _, b in rows], 1)
        self.ny, self.nx = self.H.shape
        self.x0, self.y0 = -(self.nx - 1) * self.res / 2, -(self.ny - 1) * self.res / 2

    def center(self, level, col):
        """Centro (x, y) de una parcela."""
        return self.x0 + (np.asarray(level) + 0.5) * self.tile - self.res / 2, self.y0 + (np.asarray(col) + 0.5) * self.tile - self.res / 2

    def install(self, m, name="terrain"):
        """Carga las alturas en un MjModel ya compilado (texto XML con millones de números, no)."""
        m.hfield_data[:] = self.normalized()

    def normalized(self):
        lo, hi = self.zrange or (float(self.H.min()), float(self.H.max()))
        assert self.H.min() >= lo and self.H.max() <= hi, (self.H.min(), self.H.max())
        return ((self.H - lo) / (hi - lo)).ravel().astype(np.float32)

    def hfield(self):
        lo, hi = self.zrange or (float(self.H.min()), float(self.H.max()))
        span = hi - lo
        return dict(nrow=self.ny, ncol=self.nx, size=(-self.x0, -self.y0, span, 0.3), pos=(0, 0, lo),
                    elevation="", obstacles=[])
