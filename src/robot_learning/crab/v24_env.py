"""Hexápodo v24 (18 servos, sin brazos) con nuestro PPO: puente entre su entorno en JAX y PyTorch.

El entorno, la marcha de referencia y los ajustes son los de hexapodo_v24_rl y se IMPORTAN de ahí: aquí no se
copia ni se cambia nada del robot. Este archivo solo hace tres cosas:

  1. V24Env      misma interfaz que CrabEnv (obs, step, ...), pero por dentro corre MJX. Los datos pasan de
                 JAX a PyTorch por DLPack: ambos miran la misma memoria de la GPU, sin copias por la CPU.
  2. V24         configuración de entrenamiento, leída de config.py.
  3. export_npz  guarda la política como la espera control.PoliticaNumpy (evaluar.py y el robot real).

  runs/entrenar.sh NOMBRE --cfg v24 --steps 100e6
  cd src/robot_learning/crab/hexapodo_v24_rl && ../../../../.venv-v24/bin/python evaluar.py RUTA/politica.npz
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")      # si no, JAX reserva la GPU y no deja nada a PyTorch
import jax
import numpy as np
import torch

V24_DIR = Path(__file__).parent / "hexapodo_v24_rl"
sys.path.insert(0, str(V24_DIR))                                     # sus módulos se importan entre sí por nombre corto
import config as C  # noqa: E402
import control as K  # noqa: E402
from brax.envs.wrappers import training as W  # noqa: E402
from env import Hexapodo  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")         # por defecto JAX redondea los productos en la GPU (TF32)

_P = C.PPO
# std: con 0.15 (el de train.py) caminar daba premio negativo por `exceso`; ver docs/crab_v24.md
V24 = dict(
    env="v24", std=0.07, rew={**C.RECOMPENSAS, "caida": C.CAIDA},
    # Red: la que entiende control.PoliticaNumpy (SiLU, sin recortar la observación).
    net=dict(h=C.RED_POLITICA, hv=C.RED_VALOR, act="SiLU", clip=1e6),
    ppo=dict(lr=_P["learning_rate"], gam=_P["discounting"], lam=_P["gae_lambda"], ent=_P["entropy_cost"], clip=_P["clipping_epsilon"],
             scale=_P["reward_scaling"], epochs=_P["num_updates_per_batch"], mb=_P["num_minibatches"],
             H=_P["unroll_length"] * _P["batch_size"] * _P["num_minibatches"] // _P["num_envs"]))      # mismos datos por robot y actualización
RESORTEO = _P["num_timesteps"] // _P["num_evals"]                    # pasos entre sorteos de masas, fricción, etc.


def to_torch(x):
    return torch.from_dlpack(x.block_until_ready())


class V24Env:
    """N hexápodos v24 en la GPU. obs: [N, 198] (lo que mide el robot); priv: [N, 140] (solo el crítico)."""

    def __init__(self, n=4096, seed=0, azar=True, empujes=True):
        self.n, self.cfg = n, V24
        self.jenv = W.wrap(Hexapodo(azar=azar, empujes=empujes), episode_length=_P["episode_length"], action_repeat=1)
        self._reset, self._step = jax.jit(self.jenv.reset), jax.jit(self.jenv.step)
        self.key = jax.random.PRNGKey(seed)
        self.reset_all()
        self.nact, self.nobs, self.nobs_v = 18, self.obs().shape[1], self.priv().shape[1]

    def reset_all(self):
        """Robots nuevos: otras masas, servos, fricción, pendiente y retardo. Tiempos desfasados entre sí."""
        self.key, a, b = jax.random.split(self.key, 3)
        self.s = self._reset(jax.random.split(a, self.n))
        self.s.info["steps"] = jax.random.randint(b, (self.n,), 0, _P["episode_length"] - 100).astype(self.s.info["steps"].dtype)

    def obs(self):
        return to_torch(self.s.obs["state"]).clone()

    def priv(self):
        return to_torch(self.s.obs["privileged_state"]).clone()

    def step(self, a):
        torch.cuda.synchronize()                                     # que PyTorch termine de escribir antes de que JAX lea
        self.s = s = self._step(self.s, jax.dlpack.from_dlpack(a.detach().contiguous()))
        done, tout = to_torch(s.done) > 0.5, to_torch(s.info["truncation"]) > 0.5
        met = {k: to_torch(v).clone() for k, v in s.metrics.items()}
        info = dict(timeout=tout.clone(), fell=(done & ~tout), ratio=tout.float(),       # éxito = aguantar el episodio entero
                    terms={k: met[k] * C.DT for k in C.RECOMPENSAS} | {"caida": met["caida"] * C.CAIDA * C.DT},      # ya vienen con su peso
                    extra={"error_vel_mm_s": met["error_v"] * 1000})
        return self.obs(), to_torch(s.reward).clone(), done.clone(), info


def export_npz(pol, path):
    """Política de PyTorch -> .npz de control.PoliticaNumpy."""
    L = [m for m in pol.pi if isinstance(m, torch.nn.Linear)]
    f = lambda t: t.detach().cpu().numpy()
    w = {f"w{i}": f(m.weight).T for i, m in enumerate(L)} | {f"b{i}": f(m.bias) for i, m in enumerate(L)}
    np.savez(path, media=f(pol.norm.mean), desv=f(pol.norm.var.sqrt() + 1e-2), capas=len(L), **w)


def save_extra(pol, out):
    """Junto a cada punto de control: la versión portable y una copia de los ajustes usados."""
    export_npz(pol, f"{out}/politica.npz")
    shutil.copy(V24_DIR / "config.py", f"{out}/config.py")
