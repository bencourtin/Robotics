"""Entrena PPO sobre el humanoide de MuJoCo (Gymnasium) con stable-baselines3.

Uso: uv run examples/mujoco_humanoid_ppo.py
"""

import time

import gymnasium as gym
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

env = make_vec_env("Humanoid-v5", n_envs=8)

model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./runs/mujoco_humanoid")
model.learn(total_timesteps=200_000, progress_bar=True)
model.save("checkpoints/mujoco_humanoid_ppo")

# Visor nativo de MuJoCo en vez del wrapper de gymnasium (tiene un bug conocido
# de compatibilidad con mujoco>=3.0 al arrastrar la cámara con el mouse).
eval_env = gym.make("Humanoid-v5")
obs, info = eval_env.reset()
unwrapped = eval_env.unwrapped

with mujoco.viewer.launch_passive(unwrapped.model, unwrapped.data) as viewer:
    for _ in range(1500):
        if not viewer.is_running():
            break
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        if terminated or truncated:
            obs, info = eval_env.reset()
        viewer.sync()
        time.sleep(unwrapped.dt)

eval_env.close()

print("Entrenamiento y demo terminados.")
