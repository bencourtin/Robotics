"""Movimiento de referencia para el humanoide de MuJoCo (Humanoid-v5).

Se guarda como `qpos` por frame (24 números: raíz pos(3)+quat(4) y 17 ángulos),
más los fps. Es independiente del origen (BVH, otro robot, etc.).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


@dataclass
class Motion:
    qpos: np.ndarray  # (T, 24)
    fps: float

    @property
    def duration(self) -> float:
        return (len(self.qpos) - 1) / self.fps

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, qpos=self.qpos, fps=self.fps)

    @classmethod
    def load(cls, path: str | Path) -> "Motion":
        d = np.load(path)
        return cls(d["qpos"], float(d["fps"]))

    def resample(self, dt: float) -> "Motion":
        """Reinterpola a otro paso de tiempo (el entorno corre a dt=0.015 s).

        Lineal para posición y ángulos; para el cuaternión de la raíz, lerp
        normalizado (suficiente para pasos tan pequeños).
        """
        t = np.arange(0.0, self.duration, dt)
        f = t * self.fps
        i0 = np.minimum(f.astype(int), len(self.qpos) - 2)
        a = (f - i0)[:, None]
        q0, q1 = self.qpos[i0], self.qpos[i0 + 1].copy()
        flip = np.sum(q0[:, 3:7] * q1[:, 3:7], 1) < 0   # q y -q son la misma rotación
        q1[flip, 3:7] *= -1
        q = q0 * (1 - a) + q1 * a
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        return Motion(q, 1.0 / dt)

    def velocities(self, model: mujoco.MjModel) -> np.ndarray:
        """qvel (T, nv) por diferencias finitas (respeta el cuaternión de la raíz)."""
        dt = 1.0 / self.fps
        qvel = np.zeros((len(self.qpos), model.nv))
        for t in range(len(self.qpos) - 1):
            mujoco.mj_differentiatePos(model, qvel[t], dt, self.qpos[t], self.qpos[t + 1])
        qvel[-1] = qvel[-2]
        return qvel
