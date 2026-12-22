"""Habilidades con los pies plantados: se mueve el CUERPO y la IK resuelve las patas.

No necesitan aprendizaje: si el cuerpo debe ir a la pose (posición p, rotación R) y los pies no se
mueven del suelo, cada pie, visto desde el cuerpo, tiene que ir a  Rᵀ·(pie - p).

  python -m robot_learning.crab.skills baile            abre el visor
  python -m robot_learning.crab.skills salto            busca el mejor impulso (¿despega?)
"""
from __future__ import annotations

import sys

import mujoco
import numpy as np

from . import kinematics as K
from .classic import load_feedforward
from .gait import LEGS
from .model import STAND, build_xml, stand_ctrl
from .servo import Servos, place_standing


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]]) @ np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
            @ np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]]))


class PlantedBody:
    """Lleva el cuerpo a una pose relativa a la de pie, sin mover los pies."""

    def __init__(self, m, spread=1.0):
        self.m, self.sv = m, Servos(m)
        self.ids = {n: [self.sv.names.index(f"{n}_{j}") for j in ("hip", "knee1", "knee2")] for n in LEGS}
        self.feet = {n: K.leg_fk(n, STAND) for n in LEGS}
        self.base, self.prev, self.clips = stand_ctrl(), None, 0

    def targets(self, pos=(0, 0, 0), rpy=(0, 0, 0)):
        q, R = self.base.copy(), rot(*rpy)
        for n in LEGS:
            r = K.leg_ik(n, R.T @ (self.feet[n] - np.asarray(pos)))
            self.clips += not r.ok
            q[self.ids[n]] = np.clip(r.q, [K.LEG_LIMITS[j][0] for j in ("hip", "knee1", "knee2")],
                                     [K.LEG_LIMITS[j][1] for j in ("hip", "knee1", "knee2")])
        return q

    def step(self, d, q, dt=0.01, ff=True):
        qd = np.zeros_like(q) if self.prev is None else (q - self.prev) / dt
        self.prev = q
        tau = None
        if ff:
            R = d.xmat[1].reshape(3, 3)
            tau = load_feedforward(self.sv, d, self.ids, {n: R.T @ [0, 0, d.sensor(f"{n}_touch").data[0]] for n in LEGS})
        self.sv.step(d, q, int(round(dt / self.m.opt.timestep)), tau_ff=tau, qd_target=qd)


# ------------------------------------------------------------------ baile
BPM = 72


def dance(t):
    """Pose del cuerpo en el instante t (s). Una vuelta = 32 tiempos: lado a lado, arriba y abajo,
    las dos a la vez (un ocho) y meneo de cadera. Cada tramo entra y sale suave."""
    b = t * BPM / 60                                    # tiempos musicales
    part, u = int(b // 8) % 4, (b % 8) / 8
    env = np.clip(min(u, 1 - u) * 8, 0, 1)
    env = env * env * (3 - 2 * env)
    s, c = np.sin(np.pi * b), np.cos(np.pi * b)         # un vaivén cada 2 tiempos
    if part == 0:                                       # lado a lado, inclinándose hacia donde va
        p, r = (0, 0.055 * s, 0), (0.12 * s, 0, 0)
    elif part == 1:                                     # arriba y abajo
        p, r = (0, 0, -0.045 * (1 - np.cos(2 * np.pi * b / 2)) / 2 * 1.4 + 0.02), (0, 0, 0)
    elif part == 2:                                     # ocho: lado + dos rebotes por vaivén
        p, r = (0, 0.045 * s, 0.015 * np.sin(2 * np.pi * b)), (0, 0.06 * c, 0)
    else:                                               # meneo: giro del cuerpo + cabeceo
        p, r = (0.02 * c, 0.02 * s, -0.015), (0.08 * c, 0.08 * s, 0.20 * s)
    return env * np.array(p), env * np.array(r)


def arms(q, sv, t):
    """Las pinzas acompañan: suben alternadas y abren y cierran con el pulso."""
    b = t * BPM / 60
    for a, sg in (("armL", 1), ("armR", -1)):
        i = lambda j: sv.names.index(f"{a}_{j}")
        q[i("pitch")] += -0.45 + 0.25 * sg * np.sin(np.pi * b)
        q[i("elbow")] += -0.25
        q[i("claw")] = 0.6 + 0.5 * np.sin(2 * np.pi * b)
    return q


# ------------------------------------------------------------------ salto
def jump_trial(a, m=None, log=False):
    """a = (agachada, extensión, retroceso, s de impulso). Devuelve qué tan alto llegan los pies."""
    m = m or mujoco.MjModel.from_xml_string(build_xml(False))
    d, b = mujoco.MjData(m), PlantedBody(m)
    crouch, ext, tuck, push = a
    place_standing(m, d)
    b.step(d, b.targets(), 0.2)
    z0, best, com, up = d.qpos[2], 0.0, 0.0, 0
    feet = [m.geom(f"{n}_foot").id for n in LEGS]
    g0 = min(d.geom_xpos[g][2] for g in feet)
    for k in range(180):
        t = k * 0.01
        if t < 0.5:
            z = -crouch * (0.5 - 0.5 * np.cos(np.pi * t / 0.5))
        elif t < 0.5 + push:
            z = ext                                     # orden a fondo: el servo satura
        else:
            z = ext - tuck if d.qpos[2] > z0 else 0.0
        b.step(d, b.targets((0, 0, z)), ff=t < 0.5)
        h = min(d.geom_xpos[g][2] for g in feet) - g0   # el pie más bajo: >0 = los seis en el aire
        best, com, up = max(best, h), max(com, d.qpos[2] - z0), up + (h > 0.003)
    tilt = np.degrees(np.arccos(np.clip(d.xmat[1][8], -1, 1)))
    return best, com, up * 0.01, tilt, d.qpos[2] - z0


def search_jump(n=400):
    from concurrent.futures import ProcessPoolExecutor
    r = np.random.default_rng(0)
    A = [(r.uniform(0.02, 0.11), r.uniform(0.03, 0.14), r.uniform(0.0, 0.12), r.uniform(0.06, 0.25)) for _ in range(n)]
    with ProcessPoolExecutor(20) as ex:
        R = list(ex.map(jump_trial, A, chunksize=5))
    ok = [(x, a) for x, a in zip(R, A) if x[3] < 15]
    print(f"{n} impulsos probados, {len(ok)} terminan de pie")
    for x, a in sorted(ok, key=lambda v: -v[0][0])[:4]:
        print(f"  pies a {100*x[0]:.1f} cm, cuerpo +{100*x[1]:.1f} cm, {1000*x[2]:.0f} ms en el aire | agachada {100*a[0]:.0f} cm, "
              f"extensión {100*a[1]:.0f} cm, recoger {100*a[2]:.0f} cm, impulso {1000*a[3]:.0f} ms")


def run_dance(view=True, secs=None):
    m = mujoco.MjModel.from_xml_string(build_xml(False))
    d, b = mujoco.MjData(m), PlantedBody(m)
    place_standing(m, d)
    feet = [m.geom(f"{n}_foot").id for n in LEGS]
    f0, L = d.geom_xpos[feet].copy(), []

    def tick(t):
        p, r = dance(t)
        b.step(d, arms(b.targets(p, r), b.sv, t))
        L.append((d.qpos[1], d.qpos[2], np.abs(d.geom_xpos[feet] - f0).max(), np.abs(d.actuator_force[:18]).max()))

    if not view:
        for k in range(int(secs * 100)):
            tick(k * 0.01)
        A = np.array(L)
        print(f"baile {secs:.0f} s: lado a lado {100*np.ptp(A[:,0]):.1f} cm, arriba-abajo {100*np.ptp(A[:,1]):.1f} cm | pies se corren máx "
              f"{1000*A[:,2].max():.1f} mm | torque máx {A[:,3].max():.1f} de 10 N·m | IK recortada {b.clips}")
        return
    import time

    from mujoco import viewer
    with viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.5, 150, -18
        k = 0
        while v.is_running():
            t0 = time.time()
            tick(k * 0.01)
            k += 1
            if k % 2 == 0:
                v.sync()
            time.sleep(max(0, 0.01 - time.time() + t0))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "baile"
    search_jump() if what == "salto" else run_dance("--medir" not in sys.argv, 2 * 32 * 60 / BPM)
