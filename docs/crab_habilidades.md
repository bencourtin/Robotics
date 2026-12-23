# Cangrejo robot: habilidades además de caminar

Robot inicial (V1BODY) con la política `residual3`. Cada habilidad usa la herramienta más simple que sirve.

| Habilidad | Cómo | Archivo | ¿Entrena? |
|---|---|---|---|
| Baile | Pies plantados, se mueve el cuerpo (IK) | `skills.py` | No |
| Giro de 360° | La política de caminata con orden de giro | `gpu_env.py` (`yaw_max`) | No |
| Entender el entorno y rodear obstáculos | Mapa -> qué se puede cruzar -> A* | `navigate.py` | No |
| Unirlo todo | Máquina de estados con cola de órdenes | `brain.py` | No |
| Salto | RL que corrige un impulso de lazo abierto | `jump_env.py` | Sí (`salto3`) |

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

## Cerebro único (`brain.py`)
Máquina de estados: un modo activo y una cola de órdenes. Toda transición pasa por la misma postura:

    caminar / girar / navegar -> frenar y acomodar los pies -> QUIETO -> siguiente habilidad

Así cada habilidad empieza donde fue diseñada para empezar y no hay que probar todas las parejas.
- **Frenar**: marcha en el sitio mientras los pies vuelven a su lugar; la corrección de la política se apaga en
  0.5 s (cortarla de golpe daba un tirón de 29 rad/s; ahora 9-21, como al caminar).
- **Reflejo**: con órdenes directas mira 60 cm adelante y se detiene ante bordes, muros y zanjas imposibles
  (60 caminatas, 0 caídas).

Prueba completa (caminar, bailar, girar 360°, caminar de lado, girar 90°, retroceder, bailar, ir a la meta,
bailar): **7 de 8 arenas sin caerse**; la caída fue navegando (arena 4).

Pendiente: picos de 130 rad/s en el mando de las patas al caminar, girar y navegar (no en las habilidades
plantadas). Un servo real no puede seguirlos.

`python -m robot_learning.crab.brain` (visor + órdenes escritas) · `--prueba 8` (sin ventana)

## Salto
Búsqueda en lazo abierto (400 impulsos): los servos alcanzan para despegar los seis pies ~3 cm durante 0.14 s,
pero sin avanzar.

**`salto1` hizo trampa.** El examen daba 100 % de éxito a todas las distancias, con 500 ms "en el aire". Es
imposible: un vuelo de 500 ms exige subir ~30 cm y los pies subían 5. Al mirar cada paso de física aparecieron
**once rebotes seguidos** y golpes de miles de newtons. La recompensa premiaba cualquier instante con los seis
pies en el aire y sumaba todos.

**`salto2`** solo cuenta el primer vuelo tras el impulso, castiga cualquier otro despegue y mide la distancia
entre despegue y aterrizaje. Suma de recompensa por episodio, comprobada antes de entrenar:

| Salto limpio (referencia) | No saltar | Rebotes (`salto1`) |
|---|---|---|
| +218 | +60 | **-125** |

**`salto2`**: ya es un solo vuelo real (~180 ms, pies a ~4 cm, sin caídas), pero antes se arrastra hasta 32 cm para
tomar impulso, y no logra 12 ni 15 cm. Éxito: 92 % en el sitio, 64 % a 4 cm, 49 % a 8 cm, 0 % a 12 y 15 cm.

**`salto3`** (detenido a mitad, punto de 19M pasos en `salto3/parcial.pt`): castiga moverse más de 3 cm antes de
despegar y pide de 0 a 8 cm.

| Pide | Vuela | Arrastre previo | Éxito | Caídas |
|---|---|---|---|---|
| 0 cm | -1.1 cm | 1.5 cm | 79 % | 0 % |
| 2 cm | 2.4 cm | 4.8 cm | 29 % | 0 % |
| 4 cm | 4.3 cm | 9.3 cm | 0 % | 0 % |
| 8 cm | 4.7 cm | 11.9 cm | 0 % | 0 % |

En el cerebro queda activo **solo el salto en el sitio** (`JUMP_MAX = 0`): 30 saltos entre otras habilidades en 6
arenas, 0 caídas, ~150 ms de vuelo; en 9 hubo un despegue de más y en 2 se corrió 9-12 cm.

Lección: contrastar siempre el resultado con la física (altura = g·t²/8) antes de creerle a la métrica.
