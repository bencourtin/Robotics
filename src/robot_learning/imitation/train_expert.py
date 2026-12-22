"""Entrena el experto (SAC por defecto, o PPO) para Humanoid-v5.

PPO sin normalización se estanca en Humanoid (el experto se cae a los ~90 pasos).
SAC es off-policy, mucho más eficiente en muestras, y suele llegar a caminar de
verdad en 1-3M pasos.

Uso:
    uv run python -m robot_learning.imitation.train_expert --algo sac --steps 2000000
    uv run python -m robot_learning.imitation.train_expert --algo ppo --steps 5000000
Luego pasa --expert <checkpoint>.zip al resto de scripts (el algoritmo se detecta solo).
"""

import argparse

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from .expert import ENV_ID
from .policy import default_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=None, help="por defecto: 4 (SAC) / 16 (PPO)")
    ap.add_argument("--out", default=None, help="por defecto checkpoints/humanoid_<algo>_long")
    ap.add_argument("--device", default=None, help="por defecto: cuda para SAC, cpu para PPO")
    args = ap.parse_args()
    out = args.out or f"checkpoints/humanoid_{args.algo}_long"

    # Sin VecNormalize a propósito: así el experto consume obs crudas y el
    # estudiante ve exactamente lo mismo (menos piezas que sincronizar).
    if args.algo == "sac":
        n = args.envs or 4
        env = make_vec_env(ENV_ID, n_envs=n, vec_env_cls=SubprocVecEnv)
        model = SAC(
            "MlpPolicy", env, verbose=1, tensorboard_log="runs/expert",
            learning_rate=3e-4, buffer_size=1_000_000, batch_size=256,
            learning_starts=10_000, gamma=0.99, tau=0.005,
            train_freq=1, gradient_steps=n,   # n transiciones por paso -> n updates (ratio 1:1)
            policy_kwargs=dict(net_arch=[256, 256]),
            device=args.device or default_device(),   # los updates de SAC sí aprovechan la GPU
        )
    else:
        n = args.envs or 16
        env = make_vec_env(ENV_ID, n_envs=n)
        model = PPO(
            "MlpPolicy", env, verbose=1, tensorboard_log="runs/expert",
            n_steps=512, batch_size=1024, gamma=0.99, gae_lambda=0.95,
            learning_rate=3e-4, ent_coef=0.0,
            device=args.device or "cpu",              # PPO+MLP rinde mejor en CPU
        )

    # Checkpoints periódicos: puedes cortar cuando el retorno se estabilice.
    ckpt = CheckpointCallback(save_freq=max(1, 100_000 // n), save_path=f"{out}_ckpts", name_prefix=args.algo)
    model.learn(total_timesteps=args.steps, callback=ckpt, progress_bar=True,
                tb_log_name=args.algo.upper())
    model.save(out)


if __name__ == "__main__":
    main()
