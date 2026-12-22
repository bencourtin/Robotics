"""Imitation learning: behavior cloning (BC) y DAgger sobre Humanoid-v5.

Módulos:
    expert.py   carga del experto PPO y utilidades de rollout
    policy.py   política MLP del estudiante (con normalización de observaciones)
    collect.py  genera demostraciones con el experto
    bc.py       behavior cloning (aprendizaje supervisado sobre las demos)
    dagger.py   DAgger: el experto corrige al estudiante en sus propios estados
    eval.py     evalúa estudiante vs experto (y visor opcional)
"""
