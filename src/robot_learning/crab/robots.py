"""Los cuerpos disponibles. Todo lo que depende del robot vive aquí; el controlador por lotes
(gpu_walker), los terrenos (terrain_bank) y el entorno de RL (gpu_env) son comunes.

  V1BODY  modelo inicial (medidas típicas, servo de torque propio)

CONVENCIÓN del controlador: ángulos positivos BAJAN la pata. Si en un modelo es al revés, `sign` traduce
(articulación = sign · ángulo del controlador).

ESCALA `K`: tamaño respecto al primer robot. Terreno, velocidades, pasos y umbrales se multiplican por K,
así un "nivel 5" exige lo mismo, en proporción, a los dos cuerpos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import classic, gait, model as M1
from .kinematics import leg_base



@dataclass
class Robot:
    name: str
    K: float
    links: tuple                 # coxa, fémur, tibia (m)
    base: np.ndarray             # [6, 3] eje de cadera (z: altura del eje del fémur)
    yaw: np.ndarray              # [6] ángulo de montaje
    lo: np.ndarray               # [6, 3] límites, en la convención del controlador
    hi: np.ndarray
    stand: tuple                 # cadera, fémur, rodilla de pie
    sign: tuple
    legs: list                   # nombres de las patas en el modelo (para sensores)
    leg_act: list                # 18 actuadores de pata, en orden pata × articulación
    home: Callable               # -> objetivos de todos los actuadores, de pie
    build: Callable              # (bank, claws) -> MjModel
    stand_z: float               # altura del torso con los pies en el suelo
    fall_z: float                # por debajo de esto sobre el terreno, se cuenta como caída
    touch_n: float               # N para considerar apoyado un pie
    com_shift: float             # cuánto se adelantan los pies para centrar el CoM (1 = todo)
    substeps: int                # pasos de física por ciclo de control de 10 ms
    position_servo: bool         # True: el servo solo recibe un ángulo (como el real)
    power_k: float = 1.0         # para comparar potencia entre cuerpos: peso·velocidad relativos
    knee_rule: tuple | None = None   # (rodilla, fémur): con más flexión que rodilla, fémur <= valor
    foot_r: float = 0.022
    tilt_max: float = 0.2        # rad que puede compensar para llevar el cuerpo horizontal en una pendiente
    flat: float = 0.45           # semilado de la plataforma de salida (m antes de escalar): deben caber las pinzas
    swing_out: float = 0.0       # m hacia AFUERA por cada m de altura de paso (evita plegar de más la rodilla)
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ cuerpo inicial
def _v1():
    from .gait import LEGS
    b, y = zip(*(leg_base(n) for n in LEGS))
    lim = np.array([M1.LEG_LIMITS[j] for j in ("hip", "knee1", "knee2")])
    acts = [f"{l}_{j}" for l in LEGS for j in ("hip", "knee1", "knee2")]
    return Robot("v1", 1.0, (M1.COXA, M1.FEMUR, M1.TIBIA), np.array(b), np.array(y), np.tile(lim[:, 0], (6, 1)),
                 np.tile(lim[:, 1], (6, 1)), M1.STAND, (1, 1, 1), LEGS, acts, M1.stand_ctrl, None, M1.stand_height(),
                 0.07, classic.TOUCH_N, 1.0, 5, False)


V1BODY = _v1()
ROBOTS = {"v1": V1BODY}
CONFIGS = {}                 # configuraciones de entrenamiento propias de otros robots
try:                         # diseños adicionales, si están en esta copia del proyecto
    from . import robots_v10
    ROBOTS["v10"] = robots_v10.V10
    CONFIGS["v10"] = robots_v10.CONFIG
except ImportError:
    pass
