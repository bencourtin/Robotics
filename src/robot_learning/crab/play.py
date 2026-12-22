"""Visualiza la política del cangrejo (visor interactivo) o graba un video.

Uso:
    uv run python -m robot_learning.crab.play --policy checkpoints/crab/walk/final.zip --cmd 0 0.2 0
    uv run python -m robot_learning.crab.play --policy ... --cmd 0.2 0 0 --video runs/crab.mp4
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="sin política: se queda de pie (acción 0)")
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.2, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    ap.add_argument("--video", default=None, help="ruta .mp4: graba sin abrir el visor")
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    if args.video:
        os.environ.setdefault("MUJOCO_GL", "egl")

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from .env import make_env

    env = make_env(fixed_cmd=np.array(args.cmd), max_steps=10**9)
    model = norm = None
    if args.policy:
        model = PPO.load(args.policy, device="cpu")
        stats = Path(args.policy).with_name(Path(args.policy).stem + "_vecnormalize.pkl")
        norm = VecNormalize.load(str(stats), DummyVecEnv([make_env]))
        norm.training = False

    def act(obs):
        if model is None:
            return np.zeros(env.action_space.shape)
        return model.predict(norm.normalize_obs(obs), deterministic=True)[0]

    obs, _ = env.reset(seed=0)
    if args.video:
        import imageio
        frames, vel = [], []
        for _ in range(int(args.seconds / env.dt)):
            obs, _, term, _, info = env.step(act(obs))
            vel.append((info["vx"], info["vy"], info["wz"]))
            frames.append(env.render())
            if term:
                print("se cayó"); break
        imageio.mimsave(args.video, frames, fps=int(1 / env.dt))
        print(f"video: {args.video}  vel media (vx, vy, wz) = {np.round(np.mean(vel[25:], 0), 3)}  cmd = {args.cmd}")
        return

    import mujoco.viewer
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            obs, _, term, trunc, _ = env.step(act(obs))
            if term:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(env.dt)


if __name__ == "__main__":
    main()
