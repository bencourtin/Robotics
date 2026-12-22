# Etapa 2: Motion imitation desde mocap (estilo DeepMimic)

Objetivo: que el humanoide de MuJoCo reproduzca, con física, un movimiento capturado de una persona (caminar, correr, bailar...).

## Flujo

```
BVH (LAFAN1) ─► bvh.py (FK) ─► retarget.py (IK) ─► clip .npz ─► env.py ─► train.py (PPO) ─► política
                                                                         └► play.py (visor)
```

```bash
# 1. Retargeting: recorta un tramo del BVH y lo adapta al humanoide
uv run python -m robot_learning.mimic.retarget \
    --bvh data/mocap/lafan1/walk1_subject1.bvh --start 5 --end 15 --out data/mocap/clips/walk1.npz
# 2. Revisa que la referencia se ve bien (sin física)
uv run python -m robot_learning.mimic.play --motion data/mocap/clips/walk1.npz --reference
# 3. Entrena
uv run python -m robot_learning.mimic.train --motion data/mocap/clips/walk1.npz --steps 20000000
# 4. Mira el resultado
uv run python -m robot_learning.mimic.play --motion data/mocap/clips/walk1.npz --policy checkpoints/mimic/walk1/final.zip
```

Otros clips de LAFAN1 en `data/mocap/lafan1/`: `run*`, `dance*`, `jumps*`, `fight*`, `fallAndGetUp*`... (30 fps, unidades en cm).

## Retargeting: por qué IK de keypoints

El humanoide de MuJoCo tiene articulaciones con ejes diagonales (hombros) y órdenes de eje distintos a los del BVH, así que copiar ángulos Euler no funciona. En su lugar comparamos **posiciones**: para cada frame se resuelve el `qpos` que coloca cadera, rodilla, tobillo, hombro, codo, mano y cabeza donde estaban las del actor (mínimos cuadrados amortiguados con el jacobiano de MuJoCo, arrancando del frame anterior). Error típico: 1-3 cm; la cabeza ronda 7 cm (esqueletos distintos, peso bajo a propósito).

Detalles: BVH es Y-arriba y MuJoCo Z-arriba (rotación propia `(x,y,z)->(x,-z,y)`); se alinea el actor para mirar a +X; la escala sale del cociente de longitudes de pierna (≈1.0 con LAFAN1); el suelo se fija con el percentil 1 de la altura del tobillo.

## El entorno (env.py)

| Pieza | Qué hace |
|---|---|
| **RSI** | cada episodio empieza en un frame aleatorio de la referencia (pose y velocidad incluidas) |
| **Recompensa** | 0.5·pose + 0.1·velocidad + 0.3·efectores (pies/manos) + 0.1·pelvis, cada término `exp(-k·error²)` |
| **Early termination** | el episodio acaba si la pelvis se aleja >0.6 m de la referencia |
| **Fase** | `sin/cos` del avance en el clip y la diferencia con la pose objetivo, en la observación |
| **Acción "pd"** | offset sobre el ángulo de referencia del siguiente frame + control PD. Con acción 0 el robot ya intenta imitar; la red solo aprende las correcciones de equilibrio |

Línea base medida: con acción 0 el humanoide se cae a los ~47 pasos (0.7 s) pero con `r_pose≈0.5`: sigue la pose pero no mantiene el equilibrio. Ese hueco es lo que aprende PPO.

## Notas

- Referencia dependiente del clip: la política entrenada con `walk1` solo sabe hacer `walk1`. Un clip corto y cíclico (caminar 5-10 s) es lo más fácil para empezar.
- Rendimiento medido en el smoke test: ~1700 pasos/s con 4 entornos mientras otro entrenamiento ocupaba la CPU. 20M pasos son varias horas; sube `--envs` si hay núcleos libres.
- Si el aprendizaje se estanca: baja `max_dev`, prueba `action_scale` 0.3-0.7, o entrena primero un clip más fácil.
- `--mode torque` existe para comparar, pero cuesta bastante más aprender.

## Experimentos sugeridos

1. PD vs torque (`--mode`): ¿cuánto cambia la velocidad de aprendizaje?
2. Con y sin RSI (`rsi=False` en el entorno): el efecto en un movimiento largo.
3. Con y sin early termination (`max_dev` muy grande).
4. Pesos de la recompensa: ¿qué pasa si quitas el término de efectores?
5. Clips más difíciles: correr, saltar, bailar.
