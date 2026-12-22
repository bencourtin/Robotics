# Etapa 1: Behavior Cloning y DAgger

Objetivo: que un MLP (el *estudiante*) imite a una política PPO (el *experto*) en `Humanoid-v5`.

## Flujo

```
collect.py  ──►  data/demos/expert_demos.npz  ──►  bc.py  ──►  checkpoints/imitation/bc.pt
                                              └─►  dagger.py ─► checkpoints/imitation/dagger.pt
eval.py compara estudiante vs experto (retorno y duración del episodio)
```

```bash
uv run python -m robot_learning.imitation.train_expert --steps 5000000   # opcional, ver abajo
uv run python -m robot_learning.imitation.collect --episodes 50
uv run python -m robot_learning.imitation.bc --epochs 100
uv run python -m robot_learning.imitation.dagger --iterations 10
uv run python -m robot_learning.imitation.eval --policy checkpoints/imitation/dagger.pt --viewer
tensorboard --logdir runs
```

## Conceptos

**Behavior Cloning (BC).** Regresión supervisada: minimiza el MSE entre la acción del estudiante y la del experto sobre estados que el experto visitó. Simple y rápido.

**Error compuesto (covariate shift).** El estudiante nunca es perfecto. Un error pequeño lo lleva a un estado que el experto jamás visitó, ahí falla más, y los errores se acumulan. El error crece de forma cuadrática con la duración del episodio. Mira la pérdida de validación (baja) frente al retorno real (peor que el experto): ese es el síntoma.

**DAgger.** Rompe el problema: el estudiante conduce, el experto etiqueta cada estado visitado y esos pares se agregan al dataset. Así se entrena con la distribución de estados del *propio estudiante*. `beta` controla la mezcla: con prob. `beta = decay**i` ejecuta el experto (arranque estable) y baja a 0 con las iteraciones.

## Decisiones de diseño

- Normalización de observaciones fijada con las demos iniciales (las escalas de Humanoid difieren mucho).
- Validación separada por episodio, no por transición (transiciones vecinas son casi iguales).
- Evaluación con semillas distintas a las de las demos.
- El estudiante se entrena en GPU si hay; el experto corre en CPU.

## Experto débil: lee esto antes de sacar conclusiones

El checkpoint original (200k pasos de PPO) se cae a los ~54 pasos (retorno ≈ 290). Imitarlo no demuestra gran cosa. `train_expert.py` lo reentrena con más pasos (cuesta horas en CPU). Con un experto que camina cientos de pasos las diferencias BC vs DAgger se vuelven claras.

## Experimentos sugeridos

1. BC con 10, 50 y 200 episodios: ¿cuántas demos hacen falta?
2. BC vs DAgger con el mismo presupuesto de datos.
3. Efecto de `--beta-decay` (0.3, 0.5, 0.9).
4. Ruido en las demos (acciones del experto con ruido gaussiano) y su efecto en BC.
