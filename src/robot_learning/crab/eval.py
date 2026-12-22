"""Mide qué tan bien sigue la política una batería de comandos de velocidad.

Para cada comando corre un episodio de 10 s, descarta el primer segundo (arranque) y
reporta la velocidad media lograda vs. la pedida, y si se cayó.

Uso:
    uv run python -m robot_learning.crab.eval --policy checkpoints/crab/pilot1/final.zip
"""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import make_env

# Comandos de prueba (vx, vy, wz): quieto, adelante, atrás, lateral (lo típico de un cangrejo), giro.
COMMANDS = [
    (0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.2, 0.0, 0.0),
    (0.0, 0.2, 0.0), (0.0, -0.2, 0.0), (0.0, 0.0, 0.5), (0.15, 0.15, 0.0),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    model = PPO.load(args.policy, device="cpu")
    stats = Path(args.policy).with_name(Path(args.policy).stem + "_vecnormalize.pkl")
    norm = VecNormalize.load(str(stats), DummyVecEnv([make_env]))
    norm.training = False

    print(f"{'comando (vx vy wz)':>22} | {'logrado (vx vy wz)':>22} | error | cayó")
    errs = []
    for cmd in COMMANDS:
        env = make_env(fixed_cmd=np.array(cmd), max_steps=10**9)
        obs, _ = env.reset(seed=0)
        vel, fell = [], False
        for t in range(int(args.seconds / env.dt)):
            obs, _, term, _, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
            if t * env.dt >= 1.0:
                vel.append((info["vx"], info["vy"], info["wz"]))
            if term:
                fell = True
                break
        v = np.mean(vel, 0) if vel else np.full(3, np.nan)
        err = np.linalg.norm(v - np.array(cmd))
        errs.append(err)
        print(f"{str(cmd):>22} | {np.array2string(v, precision=3):>22} | {err:.3f} | {'sí' if fell else 'no'}")
    print(f"error medio: {np.nanmean(errs):.3f}")


if __name__ == "__main__":
    main()
