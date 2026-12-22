"""Experto: la política PPO entrenada con examples/mujoco_humanoid_ppo.py.

El experto es una "caja negra" obs -> acción. En imitation learning solo lo
necesitamos para (a) generar demos y (b) etiquetar estados en DAgger.
"""

import json
import zipfile
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC

ENV_ID = "Humanoid-v5"
DEFAULT_EXPERT = Path("checkpoints/mujoco_humanoid_ppo.zip")


def make_env(**kwargs) -> gym.Env:
    return gym.make(ENV_ID, **kwargs)


def detect_algo(path: str | Path):
    """Devuelve la clase SB3 (PPO o SAC) con la que se guardó el checkpoint.

    Un .zip de SB3 lleva un JSON ("data") que nombra la clase de la política;
    para SAC el módulo es stable_baselines3.sac.policies.
    """
    with zipfile.ZipFile(path) as z:
        policy_cls = json.loads(z.read("data"))["policy_class"][":serialized:"]
    # `serialized` es un pickle en base64; el nombre del módulo aparece en claro tras decodificar.
    import base64
    return SAC if b"sac" in base64.b64decode(policy_cls).lower() else PPO


class Expert:
    def __init__(self, path: str | Path = DEFAULT_EXPERT, device: str = "cpu"):
        # El experto es pequeño: en CPU va bien y deja la GPU al estudiante.
        # Sirve tanto para checkpoints PPO como SAC (se detecta solo).
        self.model = detect_algo(path).load(str(path), device=device)

    def act(self, obs: np.ndarray) -> np.ndarray:
        # deterministic=True: usamos la media de la gaussiana, sin ruido de
        # exploración. Queremos demos limpias y etiquetas consistentes.
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def rollout(env: gym.Env, act_fn, seed: int | None = None, max_steps: int = 1000):
    """Ejecuta un episodio con `act_fn(obs) -> action`.

    Devuelve (observaciones, acciones, retorno). Las observaciones son los
    estados que *visitó* quien controlaba; esto es lo que DAgger aprovecha.
    """
    obs, _ = env.reset(seed=seed)
    observations, actions, total = [], [], 0.0
    for _ in range(max_steps):
        action = act_fn(obs)
        observations.append(obs)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    return np.asarray(observations, np.float32), np.asarray(actions, np.float32), total
