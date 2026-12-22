"""Terreno con heightmap (hfield de MuJoCo) y el mapa de alturas que "percibe" el robot.

Piezas:
  - TerrainSpec: qué terreno generar (irregular, pendiente, escalones/zanjas, obstáculos, mixto).
  - generate(spec) -> World: rejilla de alturas, máscara de zonas prohibidas (zanjas),
    obstáculos sueltos (algunos OCULTOS), el XML del hfield y dos mapas:
      * true_map: todo lo que existe (para evaluar).
      * perceived_map: lo que el robot "ve" (como si viniera del lidar): SIN los obstáculos
        ocultos y con ruido opcional. Los planificadores solo usan este.

Detalles del hfield de MuJoCo (comprobados en una prueba aparte):
  - La elevación se DIVIDE por su máximo: hay que pasarla ya normalizada a [0, 1] y poner la
    escala en size[2]; el desplazamiento vertical va en pos z del geom.
  - En el atributo elevation la PRIMERA fila es y = +ry (arriba); por eso se invierte el orden.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RES = 0.02            # m por celda
X_RANGE = (-1.5, 9.5)  # extensión del terreno en x (el robot arranca en el origen, mirando a +x)
Y_RANGE = (-1.5, 1.5)
COURSE_START = 0.8    # m: hasta aquí es plano (zona de arranque)
TRENCH_DEPTH = 0.15


@dataclass
class TerrainSpec:
    kind: str = "rough"         # flat | rough | slope | slope_side | steps | obstacles | mixed
    seed: int = 0
    amp: float = 0.04           # irregular: amplitud (m)
    angle: float = 20.0         # pendientes (grados)
    hidden_frac: float = 0.3    # obstáculos: fracción oculta al mapa
    n_obstacles: int = 14
    obst_h: tuple = (0.01, 0.03)   # semialtura de los obstáculos (m): 2–6 cm de alto por defecto
    noise: float = 0.0          # ruido del mapa percibido (m, desviación típica)


@dataclass
class Obstacle:
    pos: tuple                  # centro (x, y, z)
    size: tuple                 # semiejes (sx, sy, sz)
    hidden: bool


@dataclass
class TerrainMap:
    """Rejilla de alturas con consultas útiles para planificar."""
    H: np.ndarray               # alturas [ny, nx]; H[i, j] en (x0 + j·res, y0 + i·res)
    forbidden: np.ndarray       # bool [ny, nx]: no pisar (zanjas)
    x0: float
    y0: float
    res: float = RES

    def _idx(self, x, y):
        return (np.asarray(x) - self.x0) / self.res, (np.asarray(y) - self.y0) / self.res

    def h(self, x, y):
        """Altura por interpolación bilineal (vectorizada)."""
        fx, fy = self._idx(x, y)
        ny, nx = self.H.shape
        fx = np.clip(fx, 0, nx - 1.001)
        fy = np.clip(fy, 0, ny - 1.001)
        j, i = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - j, fy - i
        H = self.H
        return ((1 - tx) * (1 - ty) * H[i, j] + tx * (1 - ty) * H[i, j + 1]
                + (1 - tx) * ty * H[i + 1, j] + tx * ty * H[i + 1, j + 1])

    def gradient(self, x, y, d=None):
        d = d or self.res
        return np.array([(self.h(x + d, y) - self.h(x - d, y)) / (2 * d),
                         (self.h(x, y + d) - self.h(x, y - d)) / (2 * d)])

    def normal(self, x, y):
        gx, gy = self.gradient(x, y, 2 * self.res)
        n = np.array([-gx, -gy, 1.0])
        return n / np.linalg.norm(n)

    def slope_deg(self, x, y):
        return np.degrees(np.arccos(np.clip(self.normal(x, y)[2], -1, 1)))

    def patch(self, x, y, r):
        """Alturas de la rejilla dentro de un radio r (para rugosidad y bordes)."""
        k = int(np.ceil(r / self.res))
        o = np.arange(-k, k + 1) * self.res
        OX, OY = np.meshgrid(o, o)
        m = OX ** 2 + OY ** 2 <= r * r + 1e-12
        return self.h(x + OX[m], y + OY[m])

    def roughness(self, x, y, r=0.025):
        return float(np.std(self.patch(x, y, r)))

    def edge(self, x, y, r=0.04):
        """Máxima diferencia de altura en un radio: grande cerca del canto de un escalón."""
        p = self.patch(x, y, r)
        return float(p.max() - p.min())

    def is_forbidden(self, x, y, r=0.0):
        fx, fy = self._idx(x, y)
        ny, nx = self.forbidden.shape
        k = int(np.ceil(r / self.res))
        j, i = int(round(float(fx))), int(round(float(fy)))
        i0, i1, j0, j1 = max(i - k, 0), min(i + k + 1, ny), max(j - k, 0), min(j + k + 1, nx)
        if i0 >= i1 or j0 >= j1:
            return True   # fuera del mapa
        return bool(self.forbidden[i0:i1, j0:j1].any())


@dataclass
class World:
    spec: TerrainSpec
    true_map: TerrainMap
    perceived_map: TerrainMap
    obstacles: list = field(default_factory=list)
    hfield: dict = field(default_factory=dict)   # lo que necesita model.build_xml


# ------------------------------------------------------------------ generación
def _value_noise(X, Y, rng, wavelength):
    """Ruido suave: rejilla gruesa aleatoria interpolada con smoothstep (base del 'Perlin')."""
    gx = np.arange(X_RANGE[0] - wavelength, X_RANGE[1] + 2 * wavelength, wavelength)
    gy = np.arange(Y_RANGE[0] - wavelength, Y_RANGE[1] + 2 * wavelength, wavelength)
    G = rng.normal(size=(len(gy), len(gx)))
    fx, fy = (X - gx[0]) / wavelength, (Y - gy[0]) / wavelength
    j, i = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - j, fy - i
    sx, sy = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    return ((1 - sx) * (1 - sy) * G[i, j] + sx * (1 - sy) * G[i, j + 1]
            + (1 - sx) * sy * G[i + 1, j] + sx * sy * G[i + 1, j + 1])


def _fractal(X, Y, rng, amp):
    """Suma de octavas (ondas largas fuertes + cortas débiles), escalada para que el pico sea ±amp."""
    n = sum(w * _value_noise(X, Y, rng, wl) for wl, w in ((0.8, 1.0), (0.4, 0.5), (0.2, 0.25), (0.1, 0.12)))
    return amp * n / np.abs(n).max()


def _blend(X, x0, width=0.4):
    """0 antes de x0, 1 después de x0 + width (entrada suave al terreno)."""
    t = np.clip((X - x0) / width, 0, 1)
    return t * t * (3 - 2 * t)


def _ramp_profile(X, x0, length, rise, plateau):
    """Perfil subida-meseta-bajada a lo largo de x."""
    up = np.clip((X - x0) / length, 0, 1)
    down = np.clip((X - (x0 + length + plateau)) / length, 0, 1)
    return rise * (up - down)


def generate(spec: TerrainSpec) -> World:
    rng = np.random.default_rng(spec.seed)
    xs = np.arange(X_RANGE[0], X_RANGE[1] + 1e-9, RES)
    ys = np.arange(Y_RANGE[0], Y_RANGE[1] + 1e-9, RES)
    X, Y = np.meshgrid(xs, ys)
    H = np.zeros_like(X)
    forb = np.zeros_like(X, dtype=bool)
    obstacles: list[Obstacle] = []
    k = spec.kind
    x = COURSE_START

    def add_rough(x_a, x_b, amp):
        w = _blend(X, x_a) * (1 - _blend(X, x_b - 0.4))
        return _fractal(X, Y, rng, amp) * w

    def add_steps(x_a, dhs=(0.03, 0.05, 0.08, -0.05, -0.08, -0.03), widths=(0.04, 0.06, 0.08)):
        """Escalones de subida y bajada y luego zanjas; devuelve dónde termina."""
        hgt, xx = 0.0, x_a
        for dh in dhs:
            hgt += dh
            H[X >= xx] = np.where(X[X >= xx] >= xx, hgt, H[X >= xx])
            xx += 0.45
        H[X >= xx] = hgt
        for wdt in widths:
            xx += 0.5
            m = (X >= xx) & (X < xx + wdt)
            H[m] = hgt - TRENCH_DEPTH
            forb[m] = True
            xx += wdt
        return xx + 0.5

    def add_obstacles(x_a, x_b, n):
        for _ in range(n):
            sx, sy, sz = rng.uniform(0.02, 0.05), rng.uniform(0.02, 0.05), rng.uniform(*spec.obst_h)
            ox, oy = rng.uniform(x_a, x_b), rng.uniform(-0.45, 0.45)
            base = float(np.interp(ox, xs, H[np.argmin(np.abs(ys - oy))]))
            obstacles.append(Obstacle((ox, oy, base + sz), (sx, sy, sz), bool(rng.random() < spec.hidden_frac)))

    if k == "flat":
        pass
    elif k == "rough":
        H += add_rough(x, X_RANGE[1], spec.amp)
    elif k == "slope":
        L = 1.2
        H += _ramp_profile(X, x, L, np.tan(np.radians(spec.angle)) * L, 0.8)
    elif k == "slope_side":
        H += np.tan(np.radians(spec.angle)) * Y * _blend(X, x, 0.6)
    elif k == "steps":
        add_steps(x)
    elif k == "obstacles":
        add_obstacles(x + 0.2, 4.5, spec.n_obstacles)
    elif k == "mixed":
        H += add_rough(x, 2.4, spec.amp)
        H += _ramp_profile(X, 2.6, 0.8, np.tan(np.radians(spec.angle)) * 0.8, 0.5)
        xe = add_steps(4.9, dhs=(0.04, 0.06, -0.06, -0.04), widths=(0.05, 0.07))
        add_obstacles(xe - 0.3, X_RANGE[1] - 0.5, spec.n_obstacles // 2)
    else:
        raise ValueError(f"terreno desconocido: {k}")

    true_map = TerrainMap(H.copy(), forb, xs[0], ys[0])
    # Rasterizar obstáculos en el mapa VERDADERO (todos) y en el PERCIBIDO (solo los visibles).
    Hp = H.copy()
    for o in obstacles:
        (ox, oy, oz), (sx, sy, sz) = o.pos, o.size
        m = (np.abs(X - ox) <= sx) & (np.abs(Y - oy) <= sy)
        true_map.H[m] = np.maximum(true_map.H[m], oz + sz)
        if not o.hidden:
            Hp[m] = np.maximum(Hp[m], oz + sz)
    if spec.noise > 0:
        Hp = Hp + rng.normal(0, spec.noise, Hp.shape)
    perceived = TerrainMap(Hp, forb.copy(), xs[0], ys[0])

    hmin, hmax = float(H.min()), float(H.max())
    span = max(hmax - hmin, 1e-3)
    E = (H - hmin) / span                       # normalizado [0, 1] (MuJoCo divide por el máximo)
    E[0, 0] = max(E[0, 0], 0.0)
    if E.max() < 1.0:                           # terreno plano: forzar un 1 en una esquina remota
        E[-1, -1] = 1.0
        span = 1e-3
    rows = " ".join(" ".join(f"{v:.4f}" for v in row) for row in E[::-1])   # fila 0 = y máxima
    rx, ry = (xs[-1] - xs[0]) / 2, (ys[-1] - ys[0]) / 2
    hfield = dict(nrow=len(ys), ncol=len(xs), size=(rx, ry, span, 0.2),
                  pos=((xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2, hmin), elevation=rows,
                  obstacles=obstacles)
    return World(spec, true_map, perceived, obstacles, hfield)
