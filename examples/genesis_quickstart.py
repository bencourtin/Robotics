"""Escena mínima de Genesis: suelo + un robot legged de ejemplo (Unitree Go2).

Uso: uv run examples/genesis_quickstart.py
Sirve para confirmar que el backend GPU compila y simula bien en esta máquina
antes de escalar a miles de entornos paralelos para entrenamiento de RL.
"""

import genesis as gs

gs.init(backend=gs.gpu)

scene = gs.Scene(show_viewer=False)
scene.add_entity(gs.morphs.Plane())
robot = scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0, 0, 0.4)))

scene.build(n_envs=4)

for _ in range(100):
    scene.step()

print("simulación OK -", robot.get_dofs_position().shape)
