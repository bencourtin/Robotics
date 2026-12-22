"""Visualiza la política entrenada, o solo el movimiento de referencia.

Uso:
    uv run python -m robot_learning.mimic.play --motion data/mocap/clips/walk1.npz --reference
    uv run python -m robot_learning.mimic.play --motion data/mocap/clips/walk1.npz --policy checkpoints/mimic/walk1/final.zip
"""

import argparse
import time

import mujoco.viewer
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import make_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--reference", action="store_true", help="reproduce la referencia sin física")
    ap.add_argument("--mode", default="pd")
    args = ap.parse_args()

    env = make_env(args.motion, mode=args.mode, rsi=False)
    model = PPO.load(args.policy, device="cpu") if args.policy else None
    # Si se entrenó con normalización, cargamos sus estadísticas (<modelo>_vecnormalize.pkl).
    norm = None
    if args.policy:
        stats = Path(args.policy).with_name(Path(args.policy).stem + "_vecnormalize.pkl")
        if stats.exists():
            norm = VecNormalize.load(str(stats), DummyVecEnv([lambda: make_env(args.motion, mode=args.mode)]))
            norm.training = False
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            if args.reference:
                env.idx = (env.idx + 1) % env.n_frames
                env.data.qpos[:] = env.ref_q[env.idx]
                mujoco.mj_forward(env.model, env.data)
            else:
                action = model.predict(norm.normalize_obs(obs) if norm else obs, deterministic=True)[0] if model else env.action_space.sample() * 0
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    obs, _ = env.reset()
            viewer.sync()
            time.sleep(env.dt)


if __name__ == "__main__":
    main()
