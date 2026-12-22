# robot-learning

Experimentos de aprendizaje robótico en simulación (MuJoCo, Genesis).

## Estructura

```
examples/                  scripts sueltos (PPO humanoide, quickstart de Genesis)
src/robot_learning/
  imitation/               etapa 1: BC y DAgger (ver docs/etapa1_bc_dagger.md)
  mimic/                   etapa 2: motion imitation desde mocap (docs/etapa2_motion_imitation.md)
checkpoints/               modelos del experto; imitation/ para estudiantes
data/demos/                demostraciones (.npz)
data/mocap/                BVH de LAFAN1 (lafan1/) y clips retargeteados (clips/)
runs/                      logs de TensorBoard
docs/                      notas didácticas por etapa
```

## Hoja de ruta

1. **BC + DAgger** con experto PPO (hecho: código en `imitation/`)
2. **Motion imitation** desde mocap, estilo DeepMimic (hecho: código en `mimic/`, falta entrenar)
3. Imitation learning de manipulación con LeRobot (ACT, Diffusion Policy)
