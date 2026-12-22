# Cangrejo robot: habilidades además de caminar

Robot inicial (V1BODY) con la política `residual3`. Cada habilidad usa la herramienta más simple que sirve.

| Habilidad | Cómo | Archivo | ¿Entrena? |
|---|---|---|---|
| Baile | Pies plantados, se mueve el cuerpo (IK) | `skills.py` | No |
| Giro de 360° | La política de caminata con orden de giro | `gpu_env.py` (`yaw_max`) | No |
| Entender el entorno y rodear obstáculos | Mapa -> qué se puede cruzar -> A* | `navigate.py` | No |
| Salto | RL que corrige un impulso de lazo abierto | `jump_env.py` | Sí (`salto1`) |

## Baile
Si el cuerpo va a la pose (p, R) y los pies no se mueven, cada pie visto desde el cuerpo va a `Rᵀ·(pie − p)`.
72 pulsos por minuto, cuatro partes: lado a lado (12 cm), arriba y abajo (7 cm), ocho y meneo; las pinzas
acompañan. Torque máximo 4.4 de 10 N·m. `python -m robot_learning.crab.skills baile`

## Giro de 360°
`residual3` sin reentrenar, 60 robots por velocidad en terreno fácil y medio:

| Pedido | Logra | 360° en | Se corre | Caídas |
|---|---|---|---|---|
| 0.3 rad/s | 0.28 | 22 s | 5 cm | 0 |
| 0.6 | 0.55 | 12 s | 8 cm | 0 |
| 0.9 | 0.72 | 9 s | 8 cm | 0 |

El tope (~0.73 rad/s) es el largo máximo del paso, no la política.

## Entender el entorno
1. **Ver**: mapa hasta 1.6 m, con ruido; recuerda lo visto.
2. **Entender**: una zanja angosta se cruza y una ancha no. Se rellenan los huecos más angostos que 14 cm
   ("cierre" morfológico) y lo que quede como escalón de más de 13 cm es un obstáculo.
3. **Decidir**: A* que replanifica cada segundo. Lo desconocido se supone libre, así que explora, reconoce
   callejones sin salida y vuelve.

Diez arenas al azar (caminos de ~10-18 m, límite 4 minutos):

| | Llega a la meta | Se cae | Tiempo medio |
|---|---|---|---|
| Con planificador | **9/10** | 1 | 135 s |
| En línea recta | 0/10 | 10 | — |

`python -m robot_learning.crab.navigate --ver` (rojo: no puede cruzar, azul: camino, verde: meta).

## Salto
Búsqueda en lazo abierto (400 impulsos): los servos alcanzan para despegar los seis pies ~3 cm y ~0.2 s, pero
sin avanzar. La política aprende a saltar de 0 a 25 cm hacia delante y caer de pie. Éxito: 0.1 s con los seis
pies en el aire, caer a menos de 5 cm de lo pedido y no volcarse.
