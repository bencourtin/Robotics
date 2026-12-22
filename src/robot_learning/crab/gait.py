"""Marchas clásicas de hexápodo como desfases de fase entre patas.

Cada pata tiene un reloj de fase φ ∈ [0, 1) que avanza a la frecuencia de la marcha:
    φ_i(t) = (t / T + desfase_i) mod 1
    φ < 1 - β  -> VUELO (la pata va por el aire hacia delante)
    φ ≥ 1 - β  -> APOYO (la pata empuja el cuerpo)
β = "duty factor" = fracción del ciclo que cada pata pasa apoyada.

    marcha     patas en el aire   β     patas apoyadas
    trípode          3           1/2         3
    tetrápodo        2           2/3         4
    onda (wave)      1           5/6         5

Todas usan la misma duración de vuelo (0.4 s): es lo que tarda un servo en mover la pata
hacia delante sin saturar su velocidad. Así el periodo sale de β: T = vuelo / (1 - β).
Más patas apoyadas = más estable, pero más lento (cada pata empuja durante más tiempo la
misma longitud de paso máxima).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEGS = ["L0", "L1", "L2", "R0", "R1", "R2"]  # 0 = delantera, 2 = trasera
SWING_TIME = 0.4      # s
MAX_STRIDE = 0.12     # m: paso máximo (validado en check_kinematics: alcance y distancia entre pies)


@dataclass(frozen=True)
class Gait:
    name: str
    beta: float
    offsets: dict          # pata -> desfase en [0, 1)

    @property
    def period(self) -> float:
        return SWING_TIME / (1.0 - self.beta)

    @property
    def stance_time(self) -> float:
        return self.beta * self.period

    @property
    def max_speed(self) -> float:
        """Velocidad máxima: el pie recorre como mucho MAX_STRIDE durante el apoyo."""
        return MAX_STRIDE / self.stance_time


GAITS = {
    # Dos trípodes alternos: (L0, R1, L2) y (R0, L1, R2). Cada trípode es un triángulo estable.
    "tripod": Gait("trípode", 1 / 2, {"L0": 0, "R1": 0, "L2": 0, "R0": 1 / 2, "L1": 1 / 2, "R2": 1 / 2}),
    # Tres pares diagonales que se turnan: siempre quedan 4 patas en el suelo.
    "tetrapod": Gait("tetrápodo", 2 / 3, {"R0": 0, "L2": 0, "R1": 1 / 3, "L0": 1 / 3, "R2": 2 / 3, "L1": 2 / 3}),
    # Una pata por vez, de atrás hacia delante: primero un lado y luego el otro.
    "wave": Gait("onda", 5 / 6, {"L2": 0, "L1": 1 / 6, "L0": 2 / 6, "R2": 3 / 6, "R1": 4 / 6, "R0": 5 / 6}),
}


def phase(gait: Gait, leg: str, t: float):
    """Devuelve (en_vuelo, progreso σ ∈ [0,1] dentro del vuelo o del apoyo)."""
    phi = (t / gait.period + gait.offsets[leg]) % 1.0
    s = 1.0 - gait.beta
    if phi < s:
        return True, phi / s
    return False, (phi - s) / gait.beta


def swing_profile(sigma: float):
    """Perfil de vuelo: (avance horizontal h ∈ [0,1], altura relativa z ∈ [0,1]).

    h es una cicloide: arranca y termina con velocidad CERO (el pie no golpea el suelo ni
    tironea al despegar). z sube y baja suave como un coseno, máximo a mitad del vuelo.
    """
    h = sigma - np.sin(2 * np.pi * sigma) / (2 * np.pi)
    z = 0.5 * (1 - np.cos(2 * np.pi * sigma))
    return h, z


# ------------------------- Cambio de marcha automático -------------------------
ORDER = ["wave", "tetrapod", "tripod"]   # de más estable/eficiente (lenta) a más rápida
UP, DOWN = 0.85, 0.70                    # histéresis (fracción de la velocidad máxima)


def select_gait(current: str, foot_speed: float) -> str:
    """Elige la marcha según la velocidad que necesitan los pies, con histéresis.

    - Sube a la siguiente marcha si se supera el 85 % de la velocidad máxima de la actual.
    - Baja a la anterior si la demanda cae por debajo del 70 % de la máxima de la MÁS LENTA.
    La banda entre ambos umbrales evita que oscile entre dos marchas cerca del límite.
    foot_speed = máx. sobre las patas de |v + ω × p| (incluye el giro).
    """
    i = ORDER.index(current)
    while i < len(ORDER) - 1 and foot_speed > UP * GAITS[ORDER[i]].max_speed:
        i += 1
    while i > 0 and foot_speed < DOWN * GAITS[ORDER[i - 1]].max_speed:
        i -= 1
    return ORDER[i]
