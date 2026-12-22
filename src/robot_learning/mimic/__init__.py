"""Etapa 2: motion imitation (estilo DeepMimic) con mocap humano.

Flujo:
    bvh.py       lee archivos BVH y calcula la cinemática directa (posiciones 3D)
    retarget.py  adapta el movimiento al humanoide de MuJoCo (IK de keypoints)
    motion.py    formato de movimiento de referencia (.npz) y remuestreo
    env.py       entorno RL: recompensa por parecerse a la referencia
    train.py     entrena PPO sobre ese entorno
    play.py      visualiza la política o la referencia
"""
