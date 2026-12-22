"""Cinemática directa (FK) e inversa (IK) analíticas de las patas y los brazos del cangrejo.

Todo se expresa en el MARCO DEL TORSO (+x frente, +y izquierda, +z arriba), que es el que
necesita un controlador de marcha: "quiero el pie 4 cm más adelante" no depende de dónde
esté el robot en el mundo.

Las dos cadenas comparten la misma idea geométrica:
  1. Una articulación de guiñada (eje z) orienta un PLANO vertical.
  2. Dentro de ese plano hay un brazo de 2 eslabones con articulaciones de cabeceo (eje y),
     que se resuelve con la ley de los cosenos.
Convención de cabeceo: ángulo positivo = el segmento BAJA (regla de la mano derecha con
eje +y y segmento sobre +x). Por eso en el plano usamos r (horizontal, hacia fuera) y
h = -z (vertical, positiva hacia abajo).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import (ARM_FORE, ARM_LIMITS, ARM_MOUNT_X, ARM_OFFSET, ARM_SHOULDER_Y, ARM_SHOULDER_Z, ARM_UPPER,
                    COXA, FEMUR, HAND_JAW_X, CLAW_LEN, LEG_LIMITS, LEG_SPLAY, LEG_X, TIBIA, TORSO)

LEG_NAMES = [f"{s}{i}" for s in "LR" for i in range(3)]
# Punto de agarre (TCP) de la garra: centro entre las mandíbulas, medido desde la muñeca.
TCP_X = HAND_JAW_X + CLAW_LEN / 2


@dataclass
class IKResult:
    q: np.ndarray        # ángulos articulares (rad)
    reachable: bool      # ¿la geometría lo permite? (distancia dentro del alcance)
    in_limits: bool      # ¿los ángulos respetan los límites articulares?

    @property
    def ok(self) -> bool:
        return self.reachable and self.in_limits


def _rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _two_link_ik(r: float, h: float, l1: float, l2: float):
    """Brazo plano de 2 eslabones: devuelve (a, b, alcanzable) para llegar a (r, h).

    a = ángulo del primer eslabón respecto a la horizontal (positivo hacia abajo).
    b = ángulo relativo del segundo eslabón respecto al primero.
    Elegimos b > 0 ("rodilla arriba"): el segundo eslabón se dobla hacia abajo, que es la
    postura del render (fémur subiendo, tibia bajando).
    """
    d2 = r * r + h * h
    # Ley de los cosenos: d² = l1² + l2² + 2·l1·l2·cos(b)
    cos_b = (d2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    reachable = -1.0 <= cos_b <= 1.0
    b = np.arccos(np.clip(cos_b, -1.0, 1.0))
    # Ángulo al objetivo menos el ángulo que "se come" el segundo eslabón.
    a = np.arctan2(h, r) - np.arctan2(l2 * np.sin(b), l1 + l2 * np.cos(b))
    return a, b, reachable


def _within(q: np.ndarray, limits: dict, keys) -> bool:
    return all(limits[k][0] - 1e-9 <= qi <= limits[k][1] + 1e-9 for qi, k in zip(q, keys))


# ============================== PATAS ==============================

def leg_base(name: str):
    """Origen de la pata en el torso y guiñada fija del montaje (±90° menos el abanico)."""
    side = 1 if name[0] == "L" else -1
    i = int(name[1])
    return np.array([LEG_X[i], side * TORSO[1], 0.0]), side * (np.pi / 2 - LEG_SPLAY[i])


def leg_fk(name: str, q) -> np.ndarray:
    """Centro del pie (marco del torso) para q = (cadera, fémur, tibia)."""
    q1, q2, q3 = q
    base, yaw0 = leg_base(name)
    r = COXA + FEMUR * np.cos(q2) + TIBIA * np.cos(q2 + q3)   # distancia horizontal en el plano
    h = FEMUR * np.sin(q2) + TIBIA * np.sin(q2 + q3)          # cuánto baja (positivo = abajo)
    local = np.array([r * np.cos(q1), r * np.sin(q1), -h])
    return base + _rotz(yaw0) @ local


def leg_ik(name: str, p) -> IKResult:
    """Ángulos para poner el centro del pie en p (marco del torso)."""
    base, yaw0 = leg_base(name)
    local = _rotz(-yaw0) @ (np.asarray(p, float) - base)      # deshacer el montaje
    q1 = np.arctan2(local[1], local[0])                       # guiñada: apuntar el plano al pie
    r = np.hypot(local[0], local[1]) - COXA                   # el fémur empieza tras la coxa
    a, b, reach = _two_link_ik(r, -local[2], FEMUR, TIBIA)
    q = np.array([q1, a, b])
    return IKResult(q, reach, _within(q, LEG_LIMITS, ("hip", "knee1", "knee2")))


def leg_jacobian(name: str, q, eps: float = 1e-6) -> np.ndarray:
    """Jacobiano 3x3 del pie (d posición / d ángulos), por diferencias centrales.

    Sirve para estática: el torque que una fuerza F en el pie produce en las articulaciones
    es tau = Jᵀ·F (principio de los trabajos virtuales).
    """
    q = np.asarray(q, float)
    J = np.zeros((3, 3))
    for i in range(3):
        dq = np.zeros(3)
        dq[i] = eps
        J[:, i] = (leg_fk(name, q + dq) - leg_fk(name, q - dq)) / (2 * eps)
    return J


# ============================== BRAZOS ==============================

def arm_base(name: str) -> np.ndarray:
    side = 1 if name == "armL" else -1
    return np.array([ARM_MOUNT_X, side * ARM_SHOULDER_Y, ARM_SHOULDER_Z])


def arm_fk(name: str, q):
    """TCP de la garra (marco del torso) y su ángulo de ataque.

    q = (guiñada, hombro, codo, muñeca). El ángulo de ataque phi = hombro+codo+muñeca es la
    inclinación de la garra respecto a la horizontal (positivo = apunta hacia abajo).
    """
    yaw, a, b, c = q
    phi = a + b + c
    r = ARM_OFFSET + ARM_UPPER * np.cos(a) + ARM_FORE * np.cos(a + b) + TCP_X * np.cos(phi)
    h = ARM_UPPER * np.sin(a) + ARM_FORE * np.sin(a + b) + TCP_X * np.sin(phi)
    p = arm_base(name) + np.array([r * np.cos(yaw), r * np.sin(yaw), -h])
    return p, phi


def arm_ik(name: str, p, phi: float) -> IKResult:
    """Ángulos para llevar el TCP a p con ángulo de ataque phi (p.ej. pi/2 = garra vertical).

    Truco clásico de los brazos con muñeca: si fijamos la orientación de la garra, la
    posición de la MUÑECA queda determinada (retrocedemos TCP_X a lo largo de la garra), y
    lo que queda es otra vez un brazo plano de 2 eslabones.
    """
    rel = np.asarray(p, float) - arm_base(name)
    yaw = np.arctan2(rel[1], rel[0])
    r = np.hypot(rel[0], rel[1]) - ARM_OFFSET
    h = -rel[2]
    rw, hw = r - TCP_X * np.cos(phi), h - TCP_X * np.sin(phi)   # posición de la muñeca
    a, b, reach = _two_link_ik(rw, hw, ARM_UPPER, ARM_FORE)
    c = phi - a - b
    q = np.array([yaw, a, b, c])
    return IKResult(q, reach, _within(q, ARM_LIMITS, ("yaw", "pitch", "elbow", "wrist")))


def arm_ik_any(name: str, p, phis=None) -> tuple[IKResult, float]:
    """Busca un ángulo de ataque que funcione, prefiriendo la garra vertical (agarre desde arriba).

    Recorre phi desde 90° (apuntando abajo) hacia ángulos menores, y si ninguno sirve devuelve
    el mejor intento: uno geométricamente alcanzable (aunque viole límites) si existe.
    """
    if phis is None:
        phis = np.linspace(np.pi / 2, -np.pi / 2, 61)
    reachable_try = first_try = None
    for phi in phis:
        res = arm_ik(name, p, phi)
        if res.ok:
            return res, phi
        first_try = first_try or (res, phi)
        if res.reachable and reachable_try is None:
            reachable_try = (res, phi)
    return reachable_try or first_try

# La compensación de gravedad está en servo.Servos.gravity_ff (ahora el ctrl es torque).
