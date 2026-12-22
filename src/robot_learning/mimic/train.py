"""Entrena PPO para imitar un movimiento de referencia.

Uso:
    uv run python -m robot_learning.mimic.train --motion data/mocap/clips/walk1.npz --steps 20000000
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .env import make_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--mode", default="pd", choices=["pd", "torque"])
    ap.add_argument("--log-std-init", type=float, default=-1.5,
                    help="log de la desviación inicial de la política (0 = ruido enorme para offsets de ±0.5 rad)")
    ap.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                    help="normaliza observaciones (guarda las estadísticas junto al modelo)")
    ap.add_argument("--name", default=None, help="nombre de la corrida (por defecto, el del clip)")
    args = ap.parse_args()
    name = args.name or Path(args.motion).stem

    env = make_vec_env(make_env, n_envs=args.envs, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(motion_path=args.motion, mode=args.mode))
    if args.normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = PPO(
        "MlpPolicy", env, verbose=1, tensorboard_log="runs/mimic",
        n_steps=256, batch_size=2048, n_epochs=5, gamma=0.95, gae_lambda=0.95,
        learning_rate=3e-4, clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[512, 256], log_std_init=args.log_std_init),
        device="cpu",
    )
    ckpt = CheckpointCallback(save_freq=max(1, 500_000 // args.envs), save_path=f"checkpoints/mimic/{name}",
                              name_prefix="ppo",
                              save_vecnormalize=args.normalize)
    model.learn(total_timesteps=args.steps, callback=ckpt, progress_bar=True, tb_log_name=name)
    model.save(f"checkpoints/mimic/{name}/final")
    if args.normalize:
        env.save(f"checkpoints/mimic/{name}/final_vecnormalize.pkl")


if __name__ == "__main__":
    main()
