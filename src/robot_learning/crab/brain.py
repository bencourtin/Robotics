"""CEREBRO ÚNICO: un solo programa que camina, gira, baila, navega y salta, y cambia solo entre habilidades.

Máquina de estados. Hay un modo activo; una orden nueva se pone en cola y la transición pasa SIEMPRE por la
misma postura intermedia ("quieto": seis pies en su lugar, cuerpo a la altura normal):

    caminar / girar / navegar ──frenar y acomodar pies──► QUIETO ──► bailar / saltar / caminar / ...

Así cada habilidad empieza donde fue diseñada para empezar, y no hay que probar todas las parejas.

  python -m robot_learning.crab.brain                 visor + órdenes escritas en la terminal
  python -m robot_learning.crab.brain --prueba        recorrido automático sin ventana, con mediciones

Órdenes: camina [atras|izquierda|derecha] [vel] · gira [grados] · baila [s] · ve a la meta · salta (en el sitio) · para
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import unicodedata

import numpy as np
import torch

from .gait import LEGS

DT = 0.02
WALK = "checkpoints/crab/residual3/last.pt"
JUMP = "checkpoints/crab/salto3/parcial.pt"
JUMP_MAX = 0.0       # m: por ahora solo en el sitio; hacia delante se arrastra antes de despegar


class Brain:
    def __init__(self, seed=1, jump=None):
        """jump: ruta de la política de salto; None = deshabilitado (hasta verificarla)."""
        import warp as wp
        wp.config.quiet = True
        torch.set_num_threads(1)
        from .gpu_env import CrabEnv
        from .gpu_ppo import Policy
        from .live_view import CpuPhysics
        from .navigate import Arena, Navigator
        self._nav = Navigator
        ck = torch.load(WALK, map_location="cpu")
        self.arena = Arena(seed)
        torch.manual_seed(seed)
        self.env = e = CrabEnv(1, self.arena, cfg=ck["cfg"], curriculum=False, fixed=([0], [0]), dev="cpu")
        e.sim, e.ep_s, e.yaw_max = CpuPhysics(e), 1e9, 0.7
        self.pol = Policy(ck["nobs"], ck["nact"])
        self.pol.load_state_dict(ck["policy"])
        self.names = e.sim.sv.names
        self.p_walk = None
        self.jump = self._load_jump(jump) if jump else None
        self.log = []
        self.reset()

    def reset(self):
        e = self.env
        e.reset(torch.tensor([0]))
        self.p_walk = e.walker.p_nom.clone()                  # pies al caminar (adelantados para centrar el peso)
        self.mode, self.t, self.clock, self.queue = "quieto", 0.0, 0.0, collections.deque()
        self.goal, self.arg, self.fallen, self.nav = None, {}, False, self._nav(self.arena)
        self.arm_goal = e.q_t[0, 18:].numpy().copy()
        self.arm_rest = self.arm_goal.copy()
        self.feet = e.walker.foot[0].numpy().astype(float).copy()
        self._stop_begin()

    # ------------------------------------------------------------------ órdenes
    def command(self, text):
        """Convierte una frase en una orden. Devuelve lo que entendió."""
        s = unicodedata.normalize("NFD", text.lower())
        s = "".join(c for c in s if unicodedata.category(c) != "Mn")
        num = re.search(r"-?\d+(?:[.,]\d+)?", s)
        n = float(num.group().replace(",", ".")) if num else None
        if re.search(r"\b(para|alto|quieto|detente|basta)", s):
            self.queue.clear()
            return self._push("quieto")
        if "demo" in s:
            for q in ("camina 0.15", "gira 360", "baila 14", "salta", "ve a la meta", "salta", "baila 14"):
                self.command(q)
            return "demostración: camina, gira, baila, salta, va a la meta y celebra"
        if re.search(r"\bbail", s):
            return self._push("bailar", secs=n or 27.0)
        if re.search(r"\b(gira|vuelta|voltea)", s):
            d = (n or 360.0) * (-1 if "derecha" in s and (n or 1) > 0 else 1)
            return self._push("girar", angle=np.radians(d))
        if re.search(r"\b(meta|objetivo|navega)", s):
            return self._push("navegar")
        if re.search(r"\bsalt", s):
            return self._push("saltar", dist=float(np.clip((n or 0) / 100, 0, JUMP_MAX))) if self.jump else "todavía no sé saltar bien"
        if re.search(r"\b(camina|avanza|anda|adelante|retrocede)", s):
            v = float(np.clip(n if n is not None else 0.15, 0.03, 0.28))
            d = {"atras": (-1, 0), "retrocede": (-1, 0), "izquierda": (0, 1), "derecha": (0, -1)}
            dx, dy = next((x for k, x in d.items() if k in s), (1, 0))
            return self._push("caminar", v=(v * dx, v * dy), secs=6.0)
        return "no entendí"

    def _push(self, mode, **arg):
        self.queue.append((mode, arg))
        return mode + (" " + ", ".join(f"{k}={np.round(v, 2)}" for k, v in arg.items()) if arg else "")

    # ------------------------------------------------------------------ transiciones
    def _enter(self, mode, arg):
        e, w = self.env, self.env.walker
        self.log.append((round(self.clock, 2), self.mode, mode))
        self.mode, self.t, self.arg = mode, 0.0, arg
        p, yaw = self.pose()
        if mode in ("caminar", "girar", "navegar"):
            com = torch.einsum("ji,j->i", e._R()[0], e.com[0, 1] - e.xpos[0, 1])[None]
            w.reset(torch.tensor([0]), com)
            w.foot[0] = torch.tensor(self.feet, dtype=torch.float32)    # arranca con los pies donde están
            w.start[0] = w.foot[0]
            w.p_nom[:] = self.p_walk
            w.freeze[:] = False
            w.q_prev[0] = e.q_t[0, :18]
            w.fresh[:] = False
            e.act[:], e.heading[0], e.cmd[:] = 0.0, yaw, 0.0
            self.turned, self.last_yaw = 0.0, yaw
            if mode == "navegar":
                self.goal = self.arena.b
        elif mode == "saltar":
            self._jump_begin(arg["dist"], p, yaw)
        self.arm_goal = self.arm_rest.copy()

    def _stop_begin(self):
        self.stop_t = 0.0

    def _done(self):
        """La habilidad terminó: frenar (si caminaba) y volver a quieto."""
        if self.mode in ("caminar", "girar", "navegar"):
            self.log.append((round(self.clock, 2), self.mode, "frenar"))
            self.mode, self.t = "frenar", 0.0
        else:
            self._enter("quieto", {})

    def tick(self):
        """Avanza 20 ms de simulación."""
        if self.fallen:
            return
        m = self.mode
        if self.queue and m in ("caminar", "girar", "navegar", "bailar") and (self.queue[0][0] == "quieto" or m == "caminar" and self.t > self.arg["secs"]):
            self._done()
        if self.mode == "quieto" and self.t > 0.4 and self.queue:
            q = self.queue.popleft()
            if q[0] != "quieto":
                self._enter(*q)
        getattr(self, "_" + self.mode)()
        self.t += DT
        self.clock += DT
        e = self.env
        p = e.qpos[0]
        self.fallen = bool(e._R()[0, 2, 2] < 0.6 or p[2] < e.height(p[None, :2])[0] + 0.07)

    # ------------------------------------------------------------------ habilidades
    def pose(self):
        R = self.env._R()[0]
        return self.env.qpos[0, :2].numpy().astype(float), float(torch.atan2(R[1, 0], R[0, 0]))

    def _arms(self, dt):
        q = self.env.q_t[0, 18:]
        q += (torch.tensor(self.arm_goal, dtype=torch.float32) - q).clamp(-1.6 * dt, 1.6 * dt)

    def _walk_step(self, gain=1.0):
        e = self.env
        self._arms(DT)
        a = self.pol.act(e.obs())
        fade = gain * (min(1.0, self.t / 0.5) if self.mode != "frenar" else 1.0)      # la corrección entra de a poco
        hold = e.reset
        e.reset = lambda ids: None                                     # aquí las caídas las maneja el cerebro
        e.step(a * fade)
        e.reset = hold
        self.feet = e.walker.foot[0].numpy().astype(float).copy()

    def _danger(self, v):
        """Reflejo: ¿hay borde del mapa, muro o zanja imposible en los próximos 60 cm en la dirección v?"""
        from .navigate import understand
        p, yaw = self.pose()
        if round(self.t / DT) % 25 == 0:                               # mira dos veces por segundo
            self.nav.look(p)
            self.nav.blocked = understand(self.nav.known)[1]
        c, s = np.cos(yaw), np.sin(yaw)
        d = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) / np.hypot(*v)
        side = np.array([-d[1], d[0]])
        A = self.arena
        for far in np.arange(0.30, 0.61, 0.06):
            for w in (-0.24, -0.12, 0.0, 0.12, 0.24):                  # el ancho del robot, no solo el centro
                x, y = p + far * d + w * side
                i, j = int((y - A.y0) / A.res), int((x - A.x0) / A.res)
                if not (0 <= i < A.ny and 0 <= j < A.nx) or self.nav.blocked[i, j]:
                    return True
        return False

    def _caminar(self):
        e = self.env
        if self._danger(self.arg["v"]):
            self.log.append((round(self.clock, 2), "caminar", "reflejo"))
            self._done()
            return self._frenar()
        e.cmd[0, 0], e.cmd[0, 1] = self.arg["v"]
        self._walk_step()
        if self.t > self.arg["secs"] and not self.arg.get("hold"):
            self._done()

    def _girar(self):
        e = self.env
        _, yaw = self.pose()
        self.turned += (yaw - self.last_yaw + np.pi) % (2 * np.pi) - np.pi
        self.last_yaw = yaw
        left = self.arg["angle"] - self.turned
        e.cmd[:] = 0.0
        e.heading[0] = yaw + np.clip(left, -1.0, 1.0)
        self._walk_step()
        if abs(left) < 0.05 or self.t > 40:
            self._done()

    def _navegar(self):
        e = self.env
        p, yaw = self.pose()
        if round(self.t / DT) % 50 == 0:
            self.nav.look(p)
            self.nav.plan(p, self.goal)
        h, v = self.nav.steer(p, yaw, self.goal)
        e.heading[0], e.cmd[0, 0], e.cmd[0, 1] = h, v, 0.0
        self._walk_step()
        if np.linalg.norm(self.goal - p) < 0.3:
            self._done()

    def _frenar(self):
        """Marcha en el sitio (clásico) con los pies volviendo a la postura de pie; luego, plantarse."""
        e, w = self.env, self.env.walker
        e.cmd[:] = 0.0
        e.heading[0] = self.pose()[1]
        w.p_nom += (w.p0 - w.p_nom).clamp(-0.08 * DT, 0.08 * DT)
        ready = self.t > 1.0 and (w.foot[0, :, :2] - w.p0[:, :2]).norm(dim=1).max() < 0.012
        w.freeze[:] = bool(ready or self.t > 8.0)
        self._walk_step(gain=max(0.0, 1.0 - self.t / 0.5))             # y sale de a poco: cortarla daba un tirón
        if w.freeze[0] and not w.in_swing[0].any():
            self._enter("quieto", {})

    def _planted(self, pos=(0, 0, 0), rpy=(0, 0, 0)):
        """Cuerpo en la pose pedida, pies quietos (ver skills.PlantedBody), a 100 Hz."""
        from .skills import rot
        e, w = self.env, self.env.walker
        for _ in range(2):
            self._arms(0.01)
            R = rot(*rpy)
            foot = torch.tensor((self.feet - np.asarray(pos)) @ R, dtype=torch.float32)[None]
            q, _ = w.kin.ik(foot)
            q = e.q_t[:, :18] + (q.reshape(1, 18) - e.q_t[:, :18]).clamp(-0.03, 0.03)     # máx. 3 rad/s
            Rb = e._R()
            F = e.sens[:, e.i_touch][..., None] * Rb[:, 2][:, None]
            ql = e.qpos[:, e.qadr].reshape(1, 6, 3)
            e.ff[:, :18] = (e.bias[:, e.vadr].reshape(1, 6, 3) - w.kin.jt_force(ql, F)).reshape(1, 18)
            e.qd_t[:, :18] = ((q - e.q_t[:, :18]) / 0.01).clamp(-3, 3)
            e.q_t[:, :18] = q
            e.sim.step(5)

    def _quieto(self):
        # Llevar los pies medidos a la altura normal del cuerpo, suave (corrige lo que quedó de la marcha).
        z = self.env.walker.p0[:, 2].numpy()
        self.feet[:, 2] += np.clip(z - self.feet[:, 2], -0.04 * DT, 0.04 * DT)
        self._planted()

    def _bailar(self):
        from .skills import arms, dance
        p, r = dance(self.t)
        q = np.concatenate([np.zeros(18), self.arm_rest])
        from .model import stand_ctrl
        q[18:] = stand_ctrl()[18:]
        self.arm_goal = arms(q, self.env.sim.sv, self.t)[18:]
        self._planted(p, r)
        if self.t > self.arg["secs"] and np.abs(p).max() < 0.004 and np.abs(r).max() < 0.01:
            self._done()

    # ------------------------------------------------------------------ salto
    def _load_jump(self, path):
        from .gpu_ppo import Policy
        from .jump_env import JumpEnv
        ck = torch.load(path, map_location="cpu")
        j, e = JumpEnv(1, cfg=ck["cfg"], dev="cpu"), self.env
        for k in ("qpos", "qvel", "sens", "xmat", "xpos", "com", "bias", "geom", "frc", "q_t", "qd_t", "ff", "sim", "bank", "H", "F", "m"):
            setattr(j, k, getattr(e, k))                              # el mismo robot, visto por el entorno del salto
        j.reset = lambda ids: None
        pol = Policy(ck["nobs"], ck["nact"])
        pol.load_state_dict(ck["policy"])
        return j, pol

    def _jump_begin(self, dist, p, yaw):
        j, _ = self.jump
        j.t[:], j.goal[:], j.start[0], j.heading[0] = 0, dist, torch.tensor(p, dtype=torch.float32), yaw
        for v in (j.act, j.air, j.x_up, j.x_land, j.landed, j.hops):
            v[:] = 0.0
        j.was_up[:], j.prev_on[:] = False, True

    def _saltar(self):
        j, pol = self.jump
        _, _, done, i = j.step(pol.act(j.obs()))
        if done[0]:
            self.last_jump = dict(vuelo=float(i["air"][0]), distancia=float(i["x"][0]), rebotes=int(i["hops"][0]))
            self.feet = self.env.walker.p0.numpy().astype(float).copy()
            self._done()


# ---------------------------------------------------------------------- prueba automática
def test(seed, jump):
    b = Brain(seed, jump)
    e, d = b.env, b.env.sim.D[0]
    plan = ["camina 0.2", "baila 14", "gira 360", "camina izquierda", "gira 90 derecha", "camina atras", "baila 7", "ve a la meta", "baila 14"]
    if jump:
        plan[3:3] = ["salta", "salta"]
    for c in plan:
        b.command(c)
    S, seen = {}, len(b.log)
    prev = None
    while b.clock < 330 and not b.fallen:
        b.tick()
        k = b.mode
        s = S.setdefault(k, dict(t=0.0, tq=0.0, tilt=0.0, acc=0.0))
        s["t"] += DT
        s["tq"] = max(s["tq"], float(np.abs(d.actuator_force[:18]).max()))
        s["tilt"] = max(s["tilt"], float(np.degrees(np.arccos(np.clip(d.xmat[1][8], -1, 1)))))
        dq = 0.0 if prev is None else float(np.abs(e.q_t[0, :18].numpy() - prev).max()) / DT
        s["acc"] = max(s["acc"], dq)
        prev = e.q_t[0, :18].numpy().copy()
        if not b.queue and b.mode == "quieto" and b.t > 1:
            break
    print(f"arena {seed}: {'CAÍDA en ' + b.mode if b.fallen else 'completa' if not b.queue and b.mode == 'quieto' else 'sin terminar en ' + b.mode}"
          f" a los {b.clock:.0f} s | cambios de modo {len(b.log) - seen} | distancia a la meta {np.linalg.norm(b.arena.b - b.pose()[0]):.2f} m")
    print("   " + " | ".join(f"{k}: {s['t']:.0f} s, incl. {s['tilt']:.0f}°, torque {s['tq']:.0f}, mando {s['acc']:.1f} rad/s" for k, s in S.items()), flush=True)
    return b


# ---------------------------------------------------------------------- visor
KEYS = {265: "camina", 264: "camina atras", 263: "gira 45", 262: "gira 45 derecha", ord("B"): "baila", ord("V"): "gira 360",
        ord("M"): "ve a la meta", ord("J"): "salta", ord("X"): "para", ord("D"): "demo"}


def view(seed, jump):
    import threading
    import time

    import mujoco
    from mujoco import viewer
    b = Brain(seed, jump)
    inbox = collections.deque()

    def key(k):
        inbox.append("reinicia" if k == ord("R") else KEYS.get(k, ""))

    def terminal():
        print("\nEscribe una orden: camina, gira 360, baila, ve a la meta, salta, para, demo, reinicia\n", flush=True)
        while True:
            try:
                inbox.append(input("> "))
            except EOFError:
                return

    threading.Thread(target=terminal, daemon=True).start()
    m, d = b.env.m, b.env.sim.D[0]
    m.vis.headlight.ambient[:], m.vis.quality.shadowsize = 0.45, 0
    said, k = "listo", 0
    with viewer.launch_passive(m, d, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.2, 180, -30
        while v.is_running():
            t0 = time.time()
            while inbox:
                c = inbox.popleft().strip()
                if c == "reinicia":
                    b.reset()
                    said = "reiniciado"
                elif c:
                    said = b.command(c)
                    print("  ->", said, flush=True)
            b.tick()
            k += 1
            if k % 2 == 0:
                p, _ = b.pose()
                with v.lock():
                    mujoco.mjv_defaultOption(v.opt)
                    v.cam.lookat[:] = 0.9 * v.cam.lookat + 0.1 * np.array([p[0], p[1], 0.1]) if k > 2 else [p[0], p[1], 0.1]
                    S = v.user_scn
                    S.ngeom = 0

                    def ball(x, y, r, c):
                        j = np.clip(((np.array([y, x]) - b.arena.x0) / b.arena.res).astype(int), 0, b.arena.nx - 1)
                        mujoco.mjv_initGeom(S.geoms[S.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r] * 3,
                                            [x, y, max(b.arena.H[j[0], j[1]], 0) + 0.03], np.eye(3).ravel(), np.array(c, np.float32))
                        S.ngeom += 1
                    ball(*b.arena.b, 0.1, (0.1, 0.9, 0.2, 0.9))
                    if b.mode == "navegar":
                        for q in b.nav.path[::2]:
                            ball(*q, 0.02, (0.1, 0.6, 1, 1))
                        for i, j in (np.argwhere(b.nav.blocked[::8, ::8]) * 8)[:900]:
                            ball(b.arena.x0 + j * b.arena.res, b.arena.y0 + i * b.arena.res, 0.018, (1, 0.2, 0.1, 0.9))
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "haciendo\nen cola\norden\nteclas",
                             f"{'SE CAYO (R reinicia)' if b.fallen else b.mode.upper()}\n{', '.join(q[0] for q in b.queue) or '-'}\n"
                             f"{unicodedata.normalize('NFD', said).encode('ascii', 'ignore').decode()}\n"
                             "flechas: caminar/girar  V: 360  B: baile  M: meta  J: salto  X: parar  D: demo  R: reiniciar"))
                v.sync()
            time.sleep(max(0, DT - time.time() + t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", type=int, nargs="?", const=1, default=0, help="cuántas arenas recorrer sin ventana")
    ap.add_argument("--arena", type=int, default=1)
    ap.add_argument("--sin-salto", action="store_true")
    a = ap.parse_args()
    jump = JUMP if not a.sin_salto and os.path.exists(JUMP) else None
    if a.prueba:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(_test, [(s, jump) for s in range(a.arena, a.arena + a.prueba)]))
    else:
        view(a.arena, jump)


def _test(a):
    test(*a)


if __name__ == "__main__":
    main()
