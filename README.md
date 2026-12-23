# Cangrejo robot 🦀

Robot de 6 patas y 2 pinzas en MuJoCo. Un controlador clásico determinista camina, y una política de RL
entrenada en GPU lo **corrige** para cruzar terreno difícil.

![Clásico y política en el mismo terreno](docs/cangrejo.gif)

*Mismo terreno y misma salida, a 2.5x: a la izquierda el clásico se atasca a los 0.57 m; a la derecha la política
`residual3` completa los 2 m pedidos. Es un ejemplo elegido: los resultados del examen completo están en
[`docs/crab_rl_gpu.md`](docs/crab_rl_gpu.md).*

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
| Hexápodo v24 (cuerpo definitivo, sin brazos) | `hexapodo_v24_rl/` (modelo y entorno MJX), `v24_env.py`, `v24_view.py`, `v24_push_exam.py`, `v24_push_limit.py` |
| Medir y ver | `gpu_eval.py`, `live_view.py`, `compare_video.py`, `eval_*.py`, `smoothness.py` |
| Comprobaciones | `check_*.py`, `gpu_bench.py` |

## Documentación (`docs/`)

0. `ESTADO.md`: **dónde quedó el proyecto y qué sigue**, y cómo usarlo en un Mac.
1. `crab_locomocion.md`: modelo físico, cinemática y marchas clásicas.
2. `crab_terreno.md`: heightmap, elección de apoyos, pendientes, suavidad y paso a GPU.
3. `crab_rl_gpu.md`: RL residual, exámenes, límites físicos y rondas de entrenamiento.
4. `crab_habilidades.md`: baile, giros, saltos y navegación entre obstáculos.
5. `crab_v24.md`: hexápodo v24, entrenamiento y resistencia a empujes.

## Políticas incluidas

- `checkpoints/crab/residual3/last.pt`: caminar por terreno difícil (100M pasos).
- `checkpoints/crab/salto3/parcial.pt`: salto en el sitio (19M pasos, 79 % de éxito). Hacia delante no es confiable.

Son las que usa `brain.py`. `checkpoints/crab/v24a/politica.npz` es el primer intento del v24: no supera a la marcha de
referencia y está solo para comparar. Las demás políticas, los videos y las curvas no están en git. Entornos: `requirements-gpu.txt` (cangrejo)
y `requirements-v24.txt` (v24).
La etapa anterior del repositorio (imitación con un humanoide) está en el commit `5ed07b9`.
