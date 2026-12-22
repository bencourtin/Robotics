"""Demo rápida: PPO corto sobre Humanoid-v5, para ver resultados en minutos.

No es un entrenamiento serio (para eso está mujoco_humanoid_ppo.py con 200k
timesteps) - esto es solo para ver la mecánica end-to-end funcionando y una
ventana con el resultado.

Uso: uv run examples/quick_demo.py
"""

import time

import gymnasium as gym
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

env = make_vec_env("Humanoid-v5", n_envs=8)

model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./runs/quick_demo")
model.learn(total_timesteps=40_000, progress_bar=True)

# Visor nativo de MuJoCo en vez del wrapper de gymnasium (que tiene un bug
# conocido de compatibilidad con mujoco>=3.0 al arrastrar la cámara con el mouse).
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

print("Demo terminada.")
