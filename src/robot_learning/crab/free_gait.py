"""Free gait (principio 3): elegir la MEJOR pata para mover, sin patrón fijo.

En cada ciclo se ordenan las patas apoyadas por PRIORIDAD y se levantan, en ese orden, las que
cumplen todas las restricciones:

  PRIORIDAD = urgencia + equidad
    urgencia: el máximo de
              - cuánto se ha quedado el pie por detrás de su nominal respecto al recorrido
                disponible (la pata que está por quedarse sin alcance, primero), y
              - cuán cerca está de un límite articular en CUALQUIER dirección (un pie que
                quedó hacia dentro o hacia fuera también necesita moverse aunque no esté "detrás").
    equidad:  tiempo desde su último paso (que ninguna pata quede "olvidada").

  RESTRICCIONES (todas):
    1. urgencia mínima: no se da un paso si no hace falta (a velocidad 0 el robot se queda quieto).
    2. máximo de patas en el aire según la velocidad pedida: 1 (lento) / 2 / 3 (rápido).
       Así aparecen por sí solos patrones parecidos a la onda, el tetrápodo o el trípode.
    3. ninguna pata VECINA en el aire (contiguas del mismo lado).
    4. estabilidad: las patas que quedan apoyadas deben sostener el CoM, ahora y al final del
       vuelo (margen estático + predictivo, ver TerrainWalker.can_lift).
    5. debe existir un apoyo válido (foothold planning); si no, esa pata espera.
"""
from __future__ import annotations

from .gait import LEGS

# Vecinas = contiguas del MISMO lado. Se probó incluir también la de enfrente del otro lado:
# era demasiado restrictivo (en pendiente, la pata más urgente casi siempre tenía una "vecina"
# en el aire y la marcha se frenaba); la estabilidad ya la garantiza el permiso de despegue.
NEIGHBORS = {
    "L0": {"L1"}, "L1": {"L0", "L2"}, "L2": {"L1"},
    "R0": {"R1"}, "R1": {"R0", "R2"}, "R2": {"R1"},
}
URGENCY_MIN = 0.35      # fracción del recorrido: por debajo, no hace falta dar el paso
AGE_WEIGHT = 0.15       # peso de la equidad (por segundo sin dar un paso, saturado a 2 s)
JOINT_WANT = 0.25       # rad: con menos holgura articular que esto, la urgencia sube
MAX_SWING = {"wave": 1, "tetrapod": 2, "tripod": 3}


def priorities(walker, cmd, stroke_limit):
    """Lista de (prioridad, pata, urgencia) de las patas apoyadas, de mayor a menor."""
    out = []
    for n in LEGS:
        if walker.state[n] != "stance":
            continue
        urg_stroke = walker.behind(n, cmd) / stroke_limit
        urg_joint = 1.0 - walker.joint_margin(n) / JOINT_WANT     # 0 con holgura, ≥1 en el límite
        urg = max(urg_stroke, urg_joint)
        age = min(walker.t - walker.last_lift.get(n, -10.0), 2.0)
        out.append((urg + AGE_WEIGHT * age, n, urg))
    return sorted(out, reverse=True)
