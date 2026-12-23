# Estado del proyecto (2026-12-23)

## Punto de retoma: entrenamiento del v24
El hexápodo v24 (18 servos, sin brazos) es el cuerpo definitivo. Detalle y mediciones en `crab_v24.md`.

- `v24a` se detuvo a los 56M de 100M pasos: premio estancado y **no supera a la marcha de referencia** (se cae parecido con
  35-40 N y el fémur en plano sube de 1.65 a 2.18 N·m).
- El cuerpo **sí** puede resistir 35-40 N con el rango de acción actual (`v24_push_limit.py`): el problema es de aprendizaje.

**Siguiente paso, propuesto y SIN aprobar por el usuario:** en `config.py`, `CAIDA` de -20 a -150 (hipótesis: caerse cuesta
tan poco que no compensa aprender a evitarlo). Probar 20M pasos con 2 semillas (~15 min cada una en la RTX 3080):

    runs/entrenar.sh v24_caida_s0 --cfg v24 --steps 20e6 --seed 0
    runs/entrenar.sh v24_caida_s1 --cfg v24 --steps 20e6 --seed 1

Se acepta solo si **en ambas** semillas se cae menos con 35-40 N, sin perder más de 5 % de avance ni subir el torque en
plano. Examinar con `evaluar.py` y con `v24_push_exam.py` (24 momentos del paso; `evaluar.py` empuja siempre en el mismo).

**Después:**
1. Sensores de contacto en los pies: el usuario los quiere en el robot real. Cambian la observación y obligan a reentrenar,
   así que conviene agregarlos antes de la corrida larga de 100M.
2. Terreno irregular (hoy solo plano y pendientes de hasta 8°).
3. Medir un servo real: fricción, ganancia y latencia son estimadas.

## Qué se puede hacer en cada equipo
| | PC Linux (CUDA) | Mac (Apple Silicon) |
|---|---|---|
| Entrenar (`gpu_ppo`), `gpu_eval`, `v24_env`, `v24_push_limit` | Sí | **No**: el código pide CUDA |
| `evaluar.py`, `v24_push_exam.py` | Sí | Solo CPU |
| `brain.py`, `compare_video.py`, `navigate.py` | Sí | Solo CPU |

Las herramientas "solo CPU" (salvo `navigate.py`) se probaron en Linux sin CUDA; **en el Mac todavía no se ha corrido nada**.

### Preparar el Mac (macOS 14 o posterior, con `uv`)

    git clone https://github.com/bencourtin/Robotics.git && cd Robotics
    # v24: para evaluar bastan MuJoCo y NumPy (requirements-v24.txt es para CUDA y no sirve aquí)
    uv venv .venv-v24 --python 3.12
    VIRTUAL_ENV=$PWD/.venv-v24 uv pip install mujoco==4.2.0 numpy
    .venv-v24/bin/python src/robot_learning/crab/v24_push_exam.py checkpoints/crab/v24a/politica.npz
    # Cangrejo anterior (usa pyproject.toml, no requirements-gpu.txt)
    uv sync
    uv run python -m robot_learning.crab.brain --prueba

- Las ventanas interactivas (`launch_passive`) en macOS se abren con `mjpython` en lugar de `python`.
- `MUJOCO_GL=egl` es solo de Linux: en el Mac se omite.
- Flujo: editar y evaluar en el Mac, `git push`; en la PC `git pull` y entrenar. Las políticas nuevas no van a git por
  defecto: hay que agregar su excepción en `.gitignore`.

## Robot anterior (6 patas y 2 pinzas): cerrado
- `residual3` es su mejor política: 92 % en terrenos conocidos y 68 % en nunca vistos (examen difícil); el clásico, 51 % y 30 %.
- `brain.py` une caminar, girar, bailar, navegar y saltar. El salto (`salto3/parcial.pt`) sirve solo en el sitio.
- Sin resolver: picos de 130 rad/s en el mando al caminar. El usuario quiere retomar ese diagnóstico sobre el v24.

## Lecciones
- **Variedad antes que dureza:** más dificultad no mejoró en terrenos nuevos (55 a 56 %); más tipos de terreno sí (68 %).
- **Revisar si la recompensa hace trampa:** una versión premiaba caerse y el primer salto eran 11 rebotes. Verificar contando
  vuelos por paso de física, no solo con la métrica del entorno.
- **Ruido inicial del v24 en 0.07:** con 0.15 caminar da premio negativo.
- **Arranque de pie:** usar `place_standing()`; si no, quedan fuerzas internas trabadas entre las patas.
- **Ángulos en radianes** en el MJCF del cangrejo, también los `euler`.
- **Signos del v24** para reutilizar `gpu_walker`: (1, -1, -1), y restar 0.51° en la rodilla.
- No correr varios procesos pesados a la vez en la GPU: se estorban.
