"""Video lado a lado: clásico determinista y política, mismo terreno y misma salida (física de CPU).

Uso: MUJOCO_GL=egl PYTHONPATH=src python -m robot_learning.crab.compare_video TIPO NIVEL SALIDA.mp4 [--policy x.pt]
"""
import argparse

import mujoco
import numpy as np
import torch
import warp as wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("level", type=int)
    ap.add_argument("out")
    ap.add_argument("--policy", default="checkpoints/crab/residual1/last.pt")
    ap.add_argument("--hard", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    wp.config.quiet = True
    torch.set_num_threads(1)
    import imageio
    from .classic import _overlay
    from .gpu_env import V1, CrabEnv
    from .gpu_ppo import Policy
    from .live_view import CpuPhysics
    from .terrain_bank import Bank, HELDOUT
    ck = torch.load(a.policy, map_location="cpu")
    env = CrabEnv(2, Bank([a.kind] * 3, seed=a.seed, levels=[a.level] * 3, hard=a.hard), curriculum=False, fixed=([1, 1], [1, 1]), dev="cpu", claws=True, cfg=ck.get("cfg", V1))
    env.sim, env.eval_cmd = CpuPhysics(env), 0.10
    for i in (0, 1):                                  # misma semilla -> misma posición y rumbo
        torch.manual_seed(a.seed)
        env.reset(torch.tensor([i]))
    pol = Policy(ck["nobs"], ck["nact"])
    pol.load_state_dict(ck["policy"])
    m, d = env.m, mujoco.MjData(env.m)
    m.vis.headlight.ambient[:] = 0.4
    m.vis.quality.shadowsize, m.vis.quality.offsamples = 0, 0      # el terreno es grande: aligerar el dibujo
    m.light_castshadow[:] = 0
    r, cam = mujoco.Renderer(m, 480, 560), mujoco.MjvCamera()
    cam.distance, cam.elevation = 1.7, -28
    cam.azimuth = np.degrees(float(env.heading[0])) + 140
    frames, o, end = [], env.obs(), [None, None]
    for k in range(999):
        act = pol.act(o)
        act[0] = 0
        o, _, done, info = env.step(act)
        for i in (0, 1):
            if done[i] and end[i] is None:
                end[i] = f"CAYO a los {k*0.02:.0f} s"
        if k % 2 == 0:
            im = []
            for i, name in enumerate(("CLASICO (linea base)", f"POLITICA {ck['step']/1e6:.0f}M")):
                d.qpos[:] = env.qpos[i].numpy()
                mujoco.mj_kinematics(m, d)
                mujoco.mj_camlight(m, d)
                cam.lookat[:] = d.qpos[:3]
                r.update_scene(d, cam)
                im.append(_overlay(r.render(), f"{name} | {a.kind} nivel {a.level}/9" + (" (nunca visto)" if a.kind in HELDOUT else ""),
                                   end[i] or f"avance {float(info['dist'][i]):.2f} m de {k*0.002:.2f} pedidos"))
            frames.append(np.hstack(im))
    imageio.mimsave(a.out, frames, fps=25)
    print(f"RES {a.kind} {a.level}: clásico {end[0] or f'{float(env.dist[0]):.2f} m'} | política {end[1] or f'{float(env.dist[1]):.2f} m'} (pedido 2.00 m)")


if __name__ == "__main__":
    main()
