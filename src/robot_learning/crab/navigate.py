"""Comprender el entorno: qué se puede cruzar, qué hay que rodear, y por dónde ir.

Tres capas:
  1. VER      mapa de alturas solo hasta 1.6 m alrededor; lo demás es desconocido y se recuerda lo visto.
  2. ENTENDER cada celda es: libre · difícil (la política puede, pero cuesta) · imposible (rodear).
              Una zanja angosta se cruza; una ancha, no. Se decide con un "cierre" del mapa: rellenar todo
              hueco más angosto que lo que el robot cruza. Lo que quede como escalón alto es un obstáculo.
  3. DECIDIR  A* sobre ese costo, optimista con lo desconocido, replanificando cada segundo mientras camina.
La política residual3 se encarga de los pies; esta capa solo le da rumbo y velocidad.

  python -m robot_learning.crab.navigate --ver            visor (N: otra arena)
  python -m robot_learning.crab.navigate --medir 12       con planificador contra ir en línea recta
"""
from __future__ import annotations

import argparse
import heapq

import numpy as np
import torch
import torch.nn.functional as F

from .terrain_bank import RES, Bank

SIZE = 8.0                       # m de lado de la arena
GAP = 0.14                       # m: hueco más ancho que se cruza (residual3: zanjas de hasta ~15 cm)
STEP = 0.13                      # m: escalón más alto que se sube
SLOPE = 33.0                     # grados
SEE = 1.6                        # m de visión
BODY = 0.30                      # m: del centro a los pies; se ensanchan los obstáculos esa distancia
CELL = 4                         # celdas del mapa (2 cm) por celda del planificador -> 8 cm


class Arena(Bank):
    """Terreno con muros, zanjas anchas, pozos y zonas difíciles pero cruzables, entre salida y meta."""

    def __init__(self, seed=0):
        r = np.random.default_rng(seed)
        self.kinds, self.zrange, self.scale, self.res, self.flat = ["arena"], (-0.5, 0.6), 1.0, RES, 0.45
        n = int(SIZE / RES)
        self.nx = self.ny = n
        self.x0 = self.y0 = -(n - 1) * RES / 2
        c = self.x0 + np.arange(n) * RES
        X, Y = np.meshgrid(c, c)
        H, T = np.zeros((n, n)), np.zeros((n, n), bool)
        self.a, self.b = np.array([-3.2, r.uniform(-2, 2)]), np.array([3.2, r.uniform(-2, 2)])
        box = lambda x, y, sx, sy, th: (np.abs((X - x) * np.cos(th) + (Y - y) * np.sin(th)) < sx) & (np.abs(-(X - x) * np.sin(th) + (Y - y) * np.cos(th)) < sy)
        for _ in range(45):                                             # rocas y bloques cruzables
            x, y, q = *r.uniform(-3.8, 3.8, 2), r.uniform(0.05, 0.2)
            H = np.maximum(H, r.uniform(0.03, 0.08) * np.sqrt(np.clip(1 - ((X - x) ** 2 + (Y - y) ** 2) / q**2, 0, 1)))
        for _ in range(2):                                              # zanjas angostas: se cruzan
            m = box(r.uniform(-2, 2), 0, r.uniform(0.03, 0.05), 9, r.uniform(-0.3, 0.3))
            H[m], T[m] = -0.15, True
        for x in r.permutation([-1.7, 0.0, 1.7])[:3]:                   # barreras imposibles con UN paso
            gap, th = r.uniform(-2.6, 2.6), r.uniform(-0.25, 0.25)
            m = box(x, gap, 0.14, 9, th) & ~box(x, gap, 1.0, r.uniform(0.55, 0.75), th)
            if r.random() < 0.5:
                H[m] = 0.35                                             # muro
            else:
                H[m], T[m] = -0.40, True                                # zanja de 28 cm
        for p in (self.a, self.b):
            m = np.maximum(np.abs(X - p[0]), np.abs(Y - p[1])) < 0.5
            H[m], T[m] = 0, False
        self.H, self.F = H.astype(np.float32), T

    def center(self, level, col):
        return np.full(np.shape(level), self.a[0]), np.full(np.shape(level), self.a[1])


def _pool(A, r):                                   # máximo en una ventana de radio r celdas
    return F.max_pool2d(torch.as_tensor(A, dtype=torch.float32)[None, None], 2 * r + 1, 1, r)[0, 0].numpy()


def understand(H):
    """(costo por celda, imposible). H: alturas conocidas, NaN donde no se ha visto."""
    Hk = np.where(np.isnan(H), 0.0, H)
    g = int(np.ceil(GAP / RES / 2))
    closed = -_pool(-_pool(Hk, g), g)              # rellena huecos más angostos que GAP
    w = 2                                          # desnivel en ±4 cm: escalones y muros
    step = _pool(closed, w) + _pool(-closed, w)
    wide = _pool(closed, 6) + _pool(-closed, 6)    # desnivel en ±12 cm: pendiente sostenida
    bad = (step > STEP) | (wide > 0.24 * np.tan(np.radians(SLOPE)) + STEP)
    rough = _pool(Hk, 8) + _pool(-Hk, 8)           # incluye zanjas angostas: se puede, pero cuesta
    return 1.0 + 12.0 * np.clip(rough, 0, 0.2), bad & ~np.isnan(H)


class Navigator:
    def __init__(self, arena):
        self.A, self.known = arena, np.full(arena.H.shape, np.nan)
        c = arena.x0 + np.arange(arena.nx) * RES
        self.X, self.Y = np.meshgrid(c, c)
        self.path, self.blocked = None, None

    def look(self, p):
        """Mapa nuevo alrededor del robot, con 5 mm de ruido."""
        m = (self.X - p[0]) ** 2 + (self.Y - p[1]) ** 2 < SEE**2
        new = m & np.isnan(self.known)
        self.known[new] = self.A.H[new] + np.random.normal(0, 0.005, int(new.sum()))

    def plan(self, p, goal):
        cost, bad = understand(self.known)
        near = _pool(bad, int(BODY / RES)) > 0      # el cuerpo no es un punto
        soft = _pool(bad, int(1.5 * BODY / RES)) > 0
        cost = (cost + 6.0 * soft + 60.0 * near)[CELL // 2::CELL, CELL // 2::CELL]
        hard = _pool(bad, 4)[CELL // 2::CELL, CELL // 2::CELL] > 0
        cost[hard] = np.inf
        n = cost.shape[0]
        ij = lambda q: tuple(np.clip(((np.asarray(q)[::-1] - self.A.x0) / (RES * CELL)).astype(int), 0, n - 1))
        s, g = ij(p), ij(goal)
        D, prev, Q = {s: 0.0}, {}, [(0.0, s)]
        nb = [(i, j, np.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        while Q:
            _, u = heapq.heappop(Q)
            if u == g:
                break
            for di, dj, l in nb:
                v = (u[0] + di, u[1] + dj)
                if not (4 <= v[0] < n - 4 and 4 <= v[1] < n - 4):
                    continue
                c = D[u] + l * min(cost[v], 500.0)      # imposible = carísimo: si está atrapado, puede salir
                if c < D.get(v, 1e18):
                    D[v], prev[v] = c, u
                    heapq.heappush(Q, (c + np.hypot(v[0] - g[0], v[1] - g[1]), v))
        P, u = [], g
        while u in prev:
            P.append(u)
            u = prev[u]
        self.path = self.A.x0 + (np.array(P[::-1] or [g], float)[:, ::-1] * CELL + CELL / 2) * RES
        self.blocked = bad
        return self.path

    def steer(self, p, yaw, goal, v=0.18):
        """Rumbo hacia un punto 45 cm adelante en el camino; frena si tiene que girar mucho."""
        d = np.linalg.norm(self.path - p, axis=1)
        k = int(d.argmin())
        far = np.where(d[k:] > 0.45)[0]
        t = self.path[k + far[0]] if len(far) else np.asarray(goal)
        h = np.arctan2(*(t - p)[::-1])
        e = (h - yaw + np.pi) % (2 * np.pi) - np.pi
        return h, v * max(0.0, np.cos(e)) ** 2


class Walk:
    """Un robot con la política residual3 en una arena, con o sin planificador."""

    def __init__(self, seed, smart=True, policy="checkpoints/crab/residual3/last.pt"):
        import warp as wp
        wp.config.quiet = True
        torch.set_num_threads(1)
        from .gpu_env import CrabEnv
        from .gpu_ppo import Policy
        from .live_view import CpuPhysics
        ck = torch.load(policy, map_location="cpu")
        self.arena, self.smart = Arena(seed), smart
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.env = e = CrabEnv(1, self.arena, cfg=ck["cfg"], curriculum=False, fixed=([0], [0]), dev="cpu")
        e.sim, e.ep_s, e.yaw_max = CpuPhysics(e), 1e9, 0.6
        e.reset(torch.tensor([0]))
        self.pol = Policy(ck["nobs"], ck["nact"])
        self.pol.load_state_dict(ck["policy"])
        self.nav, self.t, self.fell = Navigator(self.arena), 0.0, False

    def pos(self):
        R = self.env._R()[0]
        return self.env.qpos[0, :2].numpy().astype(float), float(torch.atan2(R[1, 0], R[0, 0]))

    def tick(self):
        p, yaw = self.pos()
        g = self.arena.b
        if self.smart:
            if round(self.t / 0.02) % 50 == 0:
                self.nav.look(p)
                self.nav.plan(p, g)
            h, v = self.nav.steer(p, yaw, g)
        else:
            h = np.arctan2(*(g - p)[::-1])
            v = 0.18 * max(0.0, np.cos(h - yaw)) ** 2
        self.env.heading[0], self.env.cmd[0, 0], self.env.cmd[0, 1] = h, v, 0.0
        _, _, done, i = self.env.step(self.pol.act(self.env.obs()))
        self.t += 0.02
        self.fell |= bool(i["fell"][0])
        return np.linalg.norm(g - p) < 0.35, bool(done[0])


LIMIT = 240.0      # s


def trial(a):
    seed, smart = a
    w = Walk(seed, smart)
    best = 9.0
    while w.t < LIMIT:
        ok, done = w.tick()
        best = min(best, float(np.linalg.norm(w.arena.b - w.pos()[0]))) if not done else best
        if ok or done:
            return seed, smart, ok, w.t, w.fell, best
    return seed, smart, False, w.t, w.fell, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", action="store_true")
    ap.add_argument("--medir", type=int, default=0)
    ap.add_argument("--arena", type=int, default=0)
    a = ap.parse_args()
    if a.medir:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(14) as ex:
            R = list(ex.map(trial, [(s, k) for k in (True, False) for s in range(a.arena, a.arena + a.medir)]))
        for k, n in ((True, "con planificador"), (False, "en línea recta")):
            r = [x for x in R if x[1] == k]
            t = [x[3] for x in r if x[2]]
            print(f"{n:17}: llega {len(t)}/{len(r)}, caídas {sum(x[4] for x in r)}, tiempo medio {np.mean(t) if t else 0:.0f} s | distancia a la meta donde falló: {[round(x[5], 1) for x in r if not x[2]]}")
        return
    import time

    import mujoco
    from mujoco import viewer
    st = dict(seed=a.arena, new=True)

    def key(k):
        if k == ord("N"):
            st.update(seed=st["seed"] + 1, new=True)

    while st["new"]:
        st["new"] = False
        w = Walk(st["seed"])
        m, d = w.env.m, w.env.sim.D[0]
        m.vis.headlight.ambient[:], m.vis.quality.shadowsize = 0.45, 0
        with viewer.launch_passive(m, d, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 4.5, 180, -55
            state = "explorando"
            k = 0
            while v.is_running() and not st["new"]:
                t0 = time.time()
                if state == "explorando":
                    ok, done = w.tick()
                    state = "LLEGO A LA META" if ok else "se cayo" if done else state
                k += 1
                if k % 2 == 0:
                    p, _ = w.pos()
                    with v.lock():
                        mujoco.mjv_defaultOption(v.opt)
                        v.cam.lookat[:] = [p[0] + 0.6, p[1], 0]
                        S = v.user_scn
                        S.ngeom = 0

                        def ball(x, y, r, c, ty=mujoco.mjtGeom.mjGEOM_SPHERE):
                            j = np.clip(((np.array([y, x]) - w.arena.x0) / RES).astype(int), 0, w.arena.nx - 1)
                            mujoco.mjv_initGeom(S.geoms[S.ngeom], ty, [r, r, r], [x, y, max(w.arena.H[j[0], j[1]], 0) + 0.03], np.eye(3).ravel(), np.array(c, np.float32))
                            S.ngeom += 1
                        ball(*w.arena.b, 0.12, (0.1, 0.9, 0.2, 0.9))
                        for q in w.nav.path[::2]:
                            ball(*q, 0.02, (0.1, 0.6, 1, 1))
                        B = np.argwhere(w.nav.blocked[::8, ::8]) * 8         # lo que entendió como imposible
                        for i, j in B[:900]:
                            ball(w.arena.x0 + j * RES, w.arena.y0 + i * RES, 0.018, (1, 0.2, 0.1, 0.9))
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "estado\narena\nteclas",
                                 f"{state} ({w.t:.0f} s)\n{st['seed']}  (rojo: no puede cruzar, azul: camino, verde: meta)\nN otra arena"))
                    v.sync()
                time.sleep(max(0, 0.02 - time.time() + t0))


if __name__ == "__main__":
    main()
