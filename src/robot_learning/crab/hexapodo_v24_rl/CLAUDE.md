# Contexto para Claude Code
Hexápodo de 18 servos (6 patas x yaw, femur, knee), sin brazos. Se entrena con Brax PPO en MJX y se evalúa en MuJoCo normal.

- Frente +X, izquierda +Y. Orden de patas: FL, ML, RL, FR, MR, RR. SI y radianes.
- Acción cero = marcha en trípode de referencia (`control.referencia`). La acción es una corrección.
- `control.py` lo comparten JAX y NumPy por el argumento `xp`. No lo dupliques ni uses ahí funciones exclusivas de JAX.
- Si cambia la observación, la red o el orden de los servos, cambian a la vez `control.py`, `env.py` y `evaluar.py`, y las políticas viejas dejan de servir.
- Los límites y largos salen del CAD v24. No los cambies para que una política pase.
- Ajustes solo en `config.py`, uno a la vez, y siempre comparando con `python evaluar.py`.
- Antes de una corrida larga: `python probar.py` y un ensayo de 5 M de pasos.
- No informes un resultado sin haberlo corrido. Nada de esto se ha probado en el robot real ni en GPU.
