# Cangrejo robot 🦀

Robot de 6 patas y 2 pinzas en MuJoCo. Un controlador clásico determinista camina, y una política de RL
entrenada en GPU lo **corrige** para cruzar terreno difícil.

## Empezar

```bash
runs/entrenar.sh NOMBRE --cfg v3 --steps 100e6 [--load otra.pt]   # entrenar (terminal propia)
runs/ver_en_vivo.sh NOMBRE --nivel 6                              # verlo en MuJoCo (N, C, R)
.venv-gpu/bin/tensorboard --logdir runs/crab_gpu                  # curvas

export PYTHONPATH=src
.venv-gpu/bin/python -m robot_learning.crab.gpu_eval --bank heldout --hard 1.6 --pinzas --policy X.pt   # examen
MUJOCO_GL=egl .venv-gpu/bin/python -m robot_learning.crab.compare_video zanjas 6 salida.mp4 --policy X.pt
```

## Código (`src/robot_learning/crab/`)

| Parte | Archivos |
|---|---|
| Robot | `model.py` (cuerpo, masas), `servo.py`, `kinematics.py`, `physical_limits.py` |
| Marcha clásica | `gait.py`, `classic.py`, `stability.py` |
| Terreno con mapa (CPU) | `terrain.py`, `terrain_walker.py`, `foothold.py`, `free_gait.py`, `reflex.py` |
| RL en GPU | `gpu_walker.py`, `terrain_bank.py`, `gpu_env.py`, `gpu_ppo.py` |
| Habilidades | `brain.py` (cerebro único), `skills.py` (baile), `navigate.py` (entender y rodear), `jump_env.py` (salto), `robots.py` (cuerpos) |
| Medir y ver | `gpu_eval.py`, `live_view.py`, `compare_video.py`, `eval_*.py`, `smoothness.py` |
| Comprobaciones | `check_*.py`, `gpu_bench.py` |

## Documentación (`docs/`)

1. `crab_locomocion.md`: modelo físico, cinemática y marchas clásicas.
2. `crab_terreno.md`: heightmap, elección de apoyos, pendientes, suavidad y paso a GPU.
3. `crab_rl_gpu.md`: RL residual, exámenes, límites físicos y rondas de entrenamiento.
4. `crab_habilidades.md`: baile, giros, saltos y navegación entre obstáculos.

Las políticas (`checkpoints/`), los videos y las curvas no están en git. Entorno: `requirements-gpu.txt`.
La etapa anterior del repositorio (imitación con un humanoide) está en el commit `5ed07b9`.
