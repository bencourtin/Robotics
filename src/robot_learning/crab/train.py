"""Entrena PPO para que el cangrejo siga comandos de velocidad.

Uso:
    uv run python -m robot_learning.crab.train --steps 20000000 --name walk_v1
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .env import make_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--log-std-init", type=float, default=-1.0)
    ap.add_argument("--name", default="walk")
    args = ap.parse_args()

    env = make_vec_env(make_env, n_envs=args.envs, vec_env_cls=SubprocVecEnv)
    # Normalizar observaciones ayuda mucho: mezclan ángulos, velocidades y contactos.
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    model = PPO(
        "MlpPolicy", env, verbose=1, tensorboard_log="runs/crab",
        n_steps=256, batch_size=2560, n_epochs=5, gamma=0.99, gae_lambda=0.95,
        learning_rate=3e-4, clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[256, 256], log_std_init=args.log_std_init),
        device="cpu",
    )
    out = f"checkpoints/crab/{args.name}"
    ckpt = CheckpointCallback(save_freq=max(1, 1_000_000 // args.envs), save_path=out,
                              name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.steps, callback=ckpt, progress_bar=False, tb_log_name=args.name)
    model.save(f"{out}/final")
    env.save(f"{out}/final_vecnormalize.pkl")


if __name__ == "__main__":
    main()
