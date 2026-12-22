"""Ver EN VIVO lo que va aprendiendo la política, en el visor de MuJoCo.

La simulación del visor corre en la CPU: en la GPU competía con el entrenamiento y lo frenaba.

No dibuja los 2048 robots del entrenamiento: carga el último punto de control (se guarda cada
100 iteraciones) y lo ejecuta con un robot por tipo de terreno, recargándolo cuando cambia.

Teclas:  N siguiente robot · C alterna política / clásico puro · R reiniciar todos
Uso: PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.live_view --name residual1 --nivel 4
"""
import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
import warp as wp

from .model import build_xml
from .servo import Servos


class CpuPhysics:
    """Reemplaza la física de Warp del entorno por MuJoCo normal (misma física, comprobada en
    gpu_bench; en CPU, MuJoCo es mucho más rápido que Warp). Copia el estado de ida y vuelta."""

    def __init__(self, env):
        self.env, self.sv = env, None if env.robot.position_servo else Servos(env.m)
        self.D = [mujoco.MjData(env.m) for _ in range(env.n)]

    def step(self, nsub):
        e, env_m = self.env, self.env.m
        q, qd, ff = e.q_t.numpy(), e.qd_t.numpy(), e.ff.numpy()
        for j, d in enumerate(self.D):
            d.qpos[:], d.qvel[:] = e.qpos[j].numpy(), e.qvel[j].numpy()
            if self.sv:
                self.sv.step(d, q[j], nsub, tau_ff=ff[j], qd_target=qd[j])
            else:                                   # servos de posición: el mando es el ángulo
                d.ctrl[:] = q[j]
                mujoco.mj_step(env_m, d, nsub)
            for T, x in ((e.qpos, d.qpos), (e.qvel, d.qvel), (e.sens, d.sensordata), (e.xmat, d.xmat), (e.xpos, d.xpos),
                         (e.com, d.subtree_com), (e.bias, d.qfrc_bias), (e.geom, d.geom_xpos), (e.frc, d.actuator_force)):
                T[j] = torch.as_tensor(x, dtype=T.dtype).reshape(T[j].shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="residual1")
    ap.add_argument("--nivel", type=int, default=4)
    ap.add_argument("--reservados", action="store_true", help="terrenos que la política nunca ve al entrenar")
    ap.add_argument("--terrenos", default="irregular,escalera+,zanjas,bloques,mezcla", help="hasta 5 van en tiempo real")
    ap.add_argument("--cfg", default="v3", help="robot y configuración si todavía no hay política guardada")
    ap.add_argument("--vel", type=float, default=0.12)
    a = ap.parse_args()
    wp.config.quiet = True
    torch.set_num_threads(1)        # tensores diminutos: más hilos solo estorban
    from .gpu_env import CONFIGS, CrabEnv
    from .robots import ROBOTS
    from .gpu_ppo import Policy
    from .terrain_bank import HELDOUT, Bank
    kinds = HELDOUT if a.reservados else a.terrenos.split(",")
    n = len(kinds)
    jump = False
    path = f"checkpoints/crab/{a.name}/last.pt"
    # Cada política trae su configuración; si aún no hay ninguna guardada, la de la ronda actual.
    from .gpu_env import V1
    cfg = torch.load(path, map_location="cpu").get("cfg", V1) if os.path.exists(path) else CONFIGS[a.cfg]
    K = ROBOTS[cfg.get("robot", "v1")].K
    if cfg.get("env") == "jump":                # saltos: uno por robot, a distancias distintas
        from .jump_env import JumpEnv
        kinds = [f"salto de {c} cm" for c in (0, 8, 15, 20, 25)]
        env = JumpEnv(5, Bank(["plano"] * 5, 0, levels=[0], zrange=(-0.1, 0.1)), cfg=cfg, fixed=(np.zeros(5, int), np.arange(5)), dev="cpu")
        env.goal_fixed = None
    else:
        env = CrabEnv(n, Bank(kinds, seed=77, levels=[a.nivel], hard=cfg["hard"], scale=K, flat=ROBOTS[cfg.get("robot", "v1")].flat), curriculum=False, fixed=(np.zeros(n, int), np.arange(n)), dev="cpu", cfg=cfg)
    env.sim = CpuPhysics(env)
    env.eval_cmd = a.vel * K
    n, jump = len(kinds), cfg.get("env") == "jump"
    env.reset(torch.arange(n))
    path = f"checkpoints/crab/{a.name}/last.pt"
    st = dict(robot=0, pol=True, reset=False)
    pol, stamp, step = Policy(env.nobs, env.nact), 0, 0

    def key(k):
        if k == ord("N"):
            st["robot"] = (st["robot"] + 1) % n
        elif k == ord("C"):
            st["pol"], st["reset"] = not st["pol"], True
        elif k == ord("R"):
            st["reset"] = True

    # Modelo SOLO para dibujar: terreno a la mitad de resolución, sin sombras ni suavizado. El
    # dibujo comparte la GPU con el entrenamiento, y cada milisegundo que use se lo quita.
    if env.robot.build:                      # robots con modelo propio: con sus mallas
        m = env.robot.build(env.bank, mesh=True)
    else:
        big = env.bank
        xml = build_xml(False, hfield={**big.hfield(), "nrow": big.ny // 2, "ncol": big.nx // 2}).replace(' elevation=""', "")
        m = mujoco.MjModel.from_xml_string(xml)
        small = big.H[::2, ::2]
        m.hfield_data[:] = ((small - big.H.min()) / np.ptp(big.H)).ravel()
    m.vis.headlight.ambient[:] = 0.45
    m.vis.quality.offsamples, m.vis.quality.shadowsize = 0, 0
    m.light_castshadow[:] = 0
    D = [mujoco.MjData(m) for _ in range(n)]
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    opt.geomgroup[3] = 0
    o, k = env.obs(), 0
    with mujoco.viewer.launch_passive(m, D[0], key_callback=key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.8 * K, 140, -25
        v.opt.geomgroup[3] = 0
        while v.is_running():
            t0 = time.time()
            if k % 50 == 0 and os.path.exists(path) and os.path.getmtime(path) != stamp:
                try:                                    # puede estar a medio escribir: se reintenta
                    mt, ck = os.path.getmtime(path), torch.load(path, map_location="cpu")
                    pol.load_state_dict(ck["policy"])
                    stamp, step = mt, ck["step"]
                    print(f"Política actualizada: {step/1e6:.1f}M pasos", flush=True)
                except Exception as e:
                    print("esperando el punto de control:", type(e).__name__, flush=True)
            if st["reset"]:
                env.reset(torch.arange(n))
                st["reset"], o = False, env.obs()
            use = st["pol"] and stamp
            if jump:
                env.goal[:] = torch.tensor([0.0, 0.08, 0.15, 0.20, 0.25])
                o = env.obs()
            o, _, done, _ = env.step(pol.act(o) if use else torch.zeros(n, env.nact))
            Q = env.qpos.cpu().numpy()
            i = st["robot"]
            with v.lock():
                mujoco.mjv_defaultOption(v.opt); v.opt.geomgroup[3] = 0     # N, C y R también cambian colores en MuJoCo: anularlo
                # El robot seguido es el del visor; los demás se añaden a la escena como dibujos.
                D[0].qpos[:] = Q[i]
                mujoco.mj_kinematics(m, D[0])
                v.user_scn.ngeom = 0
                for j in range(n):
                    if j != i:
                        D[j or i].qpos[:] = Q[j]
                        mujoco.mj_kinematics(m, D[j or i])
                        mujoco.mjv_addGeoms(m, D[j or i], opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, v.user_scn)
                v.cam.lookat[:] = 0.9 * v.cam.lookat + 0.1 * Q[i, :3] if k and np.linalg.norm(v.cam.lookat - Q[i, :3]) < 1 else Q[i, :3]
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         "control\nterreno\nteclas", (f"POLITICA {step/1e6:.0f}M pasos" if use else "CLASICO (linea base)")
                         + f"\n{kinds[i]}, nivel {a.nivel}/9\nN robot, C comparar, R reiniciar"))
            if k % 2 == 0:                              # dibujar a 25 cuadros/s alcanza
                v.sync()
            k += 1
            lag = time.time() - t0
            if k % 500 == 0:
                print(f"visor: {1000*lag:.0f} ms por cuadro (tiempo real = 20)", flush=True)
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))


if __name__ == "__main__":
    main()
