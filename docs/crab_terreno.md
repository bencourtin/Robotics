# Cangrejo robot: terreno irregular, gait scheduling y contact planning

Continuación de `crab_locomocion.md`. El controlador clásico caminaba **a ciegas**: patrón fijo de
patas, pie siempre al punto nominal y reacción solo por contacto. Esta etapa lleva el robot a
terrenos difíciles con un **heightmap de MuJoCo** e implementa seis principios de planificación:

1. Estabilidad estática · 2. Estabilidad durante el movimiento · 3. Elegir la mejor pata ·
4. Foothold planning · 5. Pendientes · 6. Reflejos ante lo inesperado.

**Percepción** (decisión de diseño): mapa local de alturas (como si viniera del lidar, con ruido
opcional) **+ obstáculos ocultos** que el mapa no ve. **Estimación de estado perfecta** (pose del
torso de la simulación): simplificación a resolver para el robot real (odometría de patas + IMU).

Código en `src/robot_learning/crab/`:

| Archivo | Qué hace |
|---|---|
| `terrain.py` | Genera el heightmap (hfield), el mapa verdadero y el percibido |
| `check_terrain.py` | Mapa vs. física (mj_ray), mapa percibido, robot apoyado, imágenes |
| `stability.py` | SSM 3D, NESM, ZMP, margen predictivo (además del SSM 2D anterior) |
| `check_stability.py` | Pruebas contra cálculos a mano |
| `terrain_walker.py` | Caminante con pies en el mundo; `run_course()` recorre un circuito |
| `foothold.py` | Elección del apoyo (principio 4) |
| `free_gait.py` | Elección de la pata (principio 3) |
| `reflex.py` | Reflejos (principio 6) |
| `eval_terrain.py` | Ablación: una mejora por vez en 7 terrenos |

## 0. El heightmap

- Rejilla de 2 cm, terreno de 11 × 3 m. Tipos: `rough` (ruido fractal tipo Perlin), `slope`
  (rampa subida-meseta-bajada), `slope_side` (pendiente lateral), `steps` (escalones de 3–8 cm y
  zanjas de 4–8 cm), `obstacles` (cajas, parte ocultas, en violeta en los videos), `mixed`.
- **Dos detalles del hfield de MuJoCo** (comprobados con una prueba, no supuestos): divide la
  elevación por su máximo (hay que pasarla normalizada y poner la escala en `size`), y en el
  atributo `elevation` la primera fila es y = +ry (hay que invertir el orden).
- `TerrainMap`: altura bilineal, normal, pendiente, rugosidad, "borde" (diferencia de alturas en
  un radio) y zonas prohibidas (zanjas).
- Sensores nuevos: `touch` en la **tibia** de cada pata.

Verificación (`check_terrain.py`): el mapa coincide con la física con error < 0.05 mm en los nodos
de la rejilla; los obstáculos ocultos no están en el mapa percibido; el ruido configurado se
reproduce (5.0 mm medidos para 5 mm pedidos).

## 1. Estabilidad estática en 3D (principio 1)

Con pies a distintas alturas, el polígono de apoyo se proyecta sobre el plano **perpendicular a
la gravedad** (no sobre el suelo). Además del SSM se calcula el **NESM** (margen energético
normalizado, Hirose): la mínima altura que hay que **subir** el CoM para volcar sobre alguna
arista. Al volcar alrededor del eje que une dos pies, el CoM describe un círculo; vuelca cuando
pasa por su punto más alto:

```
z_top = z_centro + R·sqrt(1 − u_z²)      NESM_arista = z_top − z_CoM
```

A diferencia del SSM, el NESM "ve" las alturas: una arista con un pie alto y otro bajo es más fácil
de volcar. Pruebas contra cálculo a mano (`check_stability.py`): cuadrado de pies → NESM 0.1202 m
(a mano 0.1202); con un escalón de 10 cm el SSM no cambia (0.25) pero el NESM baja a 0.104; en una
pendiente ambos llegan a cero a 51°, igual que `atan(a/h)`.

## 2. Estabilidad durante el movimiento (principio 2)

- **Margen predictivo**: margen con el CoM donde *estará* al terminar el vuelo (CoM + v·t). En un
  trípode a 0.2 m/s baja de 16.8 a 9.7 cm durante un vuelo de 0.4 s.
- **ZMP** (modelo carro-mesa): `p_zmp = p_com − (h/g)·a`. Al acelerar hacia delante se va hacia atrás
  (−4.1 cm con 2 m/s²).
- **Permiso de despegue**: una pata solo despega si las restantes sostienen el CoM con margen ≥ 3 cm
  **ahora y al final del vuelo**.
- **Gobernador de velocidad**: si un pie apoyado se queda sin recorrido (porque su despegue está
  retenido), el cuerpo **frena**. Sin esto el cuerpo seguía avanzando, el pie quedaba 16 cm atrás y
  la cadera salía de su rango.

## 3. El caminante en terreno (`TerrainWalker`)

Cambio de arquitectura respecto al clásico: **trayectoria del cuerpo + apoyos en el mundo**.

- Los pies apoyados se quedan donde aterrizaron, en coordenadas del mundo, y cada ciclo se pasan al
  marco del cuerpo deseado → IK → servos (+ feedforward de carga con la normal del mapa).
- Pose deseada del cuerpo: posición integrada del comando (atada a la real con una "correa" de 2 cm),
  altura sobre los apoyos, alabeo/cabeceo.
- Vuelo en el mundo en 3 tiempos: subir casi vertical, avanzar por encima del **perfil del terreno**
  (máximo del mapa en el camino + 3 cm), bajar casi vertical. El pie apunta 1 cm por debajo de la
  superficie para cargar el sensor al aterrizar.
- Pinzas en **postura de transporte** (puntas a ~16 cm del suelo): en reposo cuelgan casi hasta el
  suelo y chocaban con los escalones.

## 4. Foothold planning (principio 4)

Punto nominal = **heurística de Raibert** (donde estará la cadera al aterrizar + medio recorrido del
apoyo). Candidatos en una rejilla de 7 cm de radio:

- **Descartar**: zanja cerca, pendiente local > 30°, IK imposible.
- **Costo**: distancia al nominal (el doble si es por detrás: gasta recorrido) + diferencia de
  alturas en 4 cm (cantos de escalón) + rugosidad + pendiente + cercanía a límites articulares +
  falta de margen de estabilidad.
- Si no hay nada válido: búsqueda en 13 cm; si tampoco, **la pata no despega** (nunca se apoya a
  ciegas en el nominal, que podía estar dentro de una zanja).

## 5. Elegir la mejor pata: free gait (principio 3)

Prioridad = **urgencia** (máximo entre cuánto se ha quedado atrás el pie respecto a su recorrido y
cuán cerca está de un límite articular en cualquier dirección) + **equidad** (tiempo sin dar un
paso). Restricciones: urgencia mínima, máximo de patas en el aire según la velocidad (1/2/3: aparecen
solos patrones tipo onda/tetrápodo/trípode), ninguna vecina contigua en el aire, permiso de
despegue, y que exista un apoyo válido.

## 6. Pendientes (principio 5)

- **Plano del terreno**: ajustado al mapa bajo la huella del cuerpo (49 puntos) y filtrado 0.4 s.
- **Postura**: el cuerpo sigue el 70 % de la inclinación del terreno. Nivelado sobre una cuesta o un
  escalón, las patas de la parte baja no alcanzan el suelo y el robot vuelca hacia atrás (se vio en
  un escalón de 8 cm).
- **CoM cuesta arriba** `h·tanθ`, **bajar el cuerpo** en pendiente fuerte, **frenar**, y limitar la
  marcha (trípode < 12° < tetrápodo < 22° < onda).

## 7. Reflejos (principio 6)

- **Elevador**: choque en vuelo (tibia, o pie tocando con el pie ya levantado en la primera mitad del
  vuelo) → retraer atrás y arriba, subir 4 cm más y reintentar; tras 2 intentos, marcar el obstáculo
  en el mapa de planificación y elegir otro apoyo. Periodo refractario de 0.15 s.
- **Búsqueda**: no hay suelo donde el mapa decía → bajar hasta 4 cm; si no aparece, volver al punto
  de despegue y excluir la zona.
- **Tropiezo**: pie apoyado que desliza > 2 cm → re-anclar y frenar 1 s.

**Estado: implementados pero contraproducentes** (ver resultados). Desactivados por defecto.

## 8. Resultados: ablación (`eval_terrain.py`, 2 semillas por terreno)

Variantes (cada una añade algo a la anterior): **A** clásico ciego · **B** mapa + apoyo nominal ·
**C** + foothold planning · **D** + pendientes · **E** + free gait · **F** = D + reflejos.

Éxitos (llegar al final sin caer):

| Terreno | A | B | C | **D** | E | F |
|---|---|---|---|---|---|---|
| Irregular 5 cm | 2/2 | 2/2 | 2/2 | **2/2** | 2/2 | 1/2 |
| Escalones y zanjas | 0/2 | 0/2 (2 caídas) | 2/2 | **2/2** | 2/2 | 0/2 (2 caídas) |
| Rampa 15° | 2/2 | 2/2 | 2/2 | **2/2** | 0/2 | 0/2 (2 caídas) |
| Rampa 20° | **2/2** | 0/2 (2 caídas) | 0/2 (2 caídas) | 0/2 | 0/2 | 0/2 (2 caídas) |
| Lateral 15° | 2/2 | 0/2 (2 caídas) | 0/2 (2 caídas) | **2/2** | 0/2 | 0/2 |
| Obstáculos (60 % ocultos) | 2/2 | 2/2 | 2/2 | **2/2** | 2/2 | 1/2 |
| Mixto | 0/2 | 1/2 | 2/2 | **2/2** | 0/2 | 0/2 (2 caídas) |

- **Foothold planning (B → C)** es lo que más pesa: en escalones 194 pisadas en zanjas → 0; en el
  mixto, 82 → 0.
- **Pendientes (C → D)** rescata la pendiente lateral y reduce a la mitad el CoT en rampa 15°,
  escalones y mixto (2.4–4.1 → 1.5–1.7).
- **D** es la mejor: 6 de 7 terrenos sin caídas. Falla la rampa de 20° (se atasca, no cae).
- **Free gait (E)**: igual en irregular, escalones y obstáculos, pero lento en pendientes y mixto
  (no encaja los pasos tan bien como un patrón fijo).
- **Reflejos (F)**: caídas en 5 de 7 terrenos. El robot ya superaba los obstáculos ocultos sin
  reflejos (empuja y pasa); los reflejos lo desestabilizan.
- **Sorpresa: el clásico ciego (A) es mejor en pendientes suaves**: sube la de 20° y gasta la mitad de
  energía (CoT 0.7–0.9 frente a 1.3–1.7). Hipótesis: con los pies fijos en el mundo, las patas de D
  se empujan entre sí (fuerzas internas). Pero A no sirve en escalones (26 %) ni en el mixto (54 %).

Videos en `runs/terreno/` (D en cada terreno + comparaciones).

## 9. Errores de diseño encontrados (lo más instructivo)

1. **Cuerpo que avanza aunque las patas no puedan** → gobernador de velocidad.
2. **Volver al nominal sin apoyo válido** → el pie caía en la zanja (636 pisadas). La pata no debe
   despegar si no hay apoyo.
3. **Rango de cadera** (±0.7 rad): la pata trasera no alcanzaba más allá de una zanja; el desplazamiento
   del CoM ya le gastaba parte del rango. Ampliado a ±0.9 rad.
4. **Pinzas colgando** frenaban el cuerpo contra los escalones → postura de transporte.
5. **Pies fijos para siempre en el mundo**: cualquier deslizamiento hacía que la pata "peleara" con el
   suelo → más deslizamiento. **Copiar el pie real cada ciclo**: la pata perdía rigidez. Solución:
   **anclaje con banda muerta de 1 cm**.
6. **Bucle de un pie sin carga**: el objetivo seguía al pie hacia arriba y la altura del cuerpo (media
   de los pies) también → cuerpo a 0.56 m. Un pie sin carga vuelve a buscar suelo y la altura usa solo
   pies cargados (o el plano del mapa).
7. **Plano del terreno con 3–4 pies**: saltaba cada vez que una pata despegaba → cuerpo tambaleándose
   30°. Plano desde el mapa, filtrado.
8. **Correa contra la pose real sin restar el desplazamiento cuesta arriba**: el desplazamiento se
   sumaba en cada ciclo y el cuerpo se deslizaba hacia delante.
9. **Planificar apoyos con la velocidad del gobernador**: con el cuerpo frenado el comando era 0 y la
   pata daba pasos en el sitio para siempre frente a una zanja. Se planifica con la velocidad pedida.
10. **Reflejos**: sin periodo refractario se disparaban en cada ciclo de un mismo contacto (la
    simulación quedaba en bucle); el despegue (el pie aún toca el suelo) se confundía con un choque.
11. **Detector de caídas engañoso**: un video mostró que "cayó a 0.69 m" era en realidad un atasco de
    30 s seguido de un cambio a trípode por las correcciones de rumbo. Mirar el video antes de
    concluir.

## 10. Problemas abiertos

- Reflejos contraproducentes (rediseñar o dejar que los aprenda el RL residual).
- Rampa ≥ 20° (fuerzas internas entre patas).
- Free gait lento en pendiente.
- Siguiente paso: medir la suavidad de D y entrenar **RL residual** sobre D (ver secciones 11 y 12).

## 11. Línea base de suavidad (`smoothness.py`)

El **clásico determinista es la línea base** contra la que se mide cada política entrenada (mismos
terrenos, semillas y métricas; datos en `runs/smoothness_baseline.json`). 2 semillas por terreno.

| Terreno | Variante | Éxito | Mando (rad/s) | Jerk RMS (m/s³) | Balanceo (°/s) | Impacto (× carga) | Desliz. (cm/s) |
|---|---|---|---|---|---|---|---|
| Irregular | A / D | 2/2 · 2/2 | 1.24 / 1.73 | 142 / 244 | 5.2 / 5.5 | 2.1 / 3.1 | 0.6 / 0.7 |
| Escalones | A / D | **0/2** · 2/2 | 1.28 / 1.89 | 369 / 236 | 21.6 / 6.3 | 3.1 / 3.0 | 3.4 / 0.7 |
| Rampa 15° | A / D | 2/2 · 2/2 | 1.28 / 1.97 | 181 / 273 | 6.9 / 9.9 | 2.0 / 2.9 | 0.7 / 1.1 |
| Rampa 20° | A / D | 2/2 · **0/2** | 1.28 / 2.31 | 207 / 415 | 8.7 / 11.3 | 2.0 / 2.9 | 0.8 / 3.1 |
| Lateral 15° | A / D | 2/2 · 2/2 | 1.23 / 2.18 | 164 / 386 | 6.8 / 13.3 | 2.4 / 3.3 | 0.7 / 1.8 |
| Obstáculos | A / D | 2/2 · 2/2 | 1.29 / 1.84 | 289 / 283 | 14.9 / 10.0 | 2.9 / 3.1 | 1.9 / 0.9 |
| Mixto | A / D | **0/2** · 2/2 | 1.29 / 1.89 | 365 / 251 | 16.3 / 7.7 | 2.9 / 3.0 | 2.6 / 0.8 |

- Donde A llega, es **más suave que D** (jerk 34–57 % menor, aterrizajes más blandos), salvo en
  obstáculos, donde empatan. Donde A se atasca (escalones, mixto), D es mucho más suave.
- La suavidad solo se compara entre recorridos **completados**: quedarse quieto también es suave.

## 12. GPU: MuJoCo Warp (`gpu_bench.py`)

Entorno aparte `.venv-gpu` con `mujoco 3.13.0` + `mujoco-warp 3.13.0` (la misma versión de física que el
proyecto). Uso: `PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.gpu_bench`.

| Física (misma secuencia de mandos, CPU vs GPU) | Diferencia máx |
|---|---|
| Plano, 5 s | 0.0 mm |
| Irregular, 10 s (0.90 m) | 1.6 mm |
| Escalones, 13 s (1.13 m) | 3–4 mm |

| Velocidad de la física (pasos de control a 50 Hz, terreno mixto) | pasos/s |
|---|---|
| CPU, 22 procesos | 14 800 |
| GPU, 4096 mundos, todo choca con el terreno | 27 700 |
| GPU, 4096 mundos, solo tibias y pies | 38 100 |
| GPU, 4096 mundos, solo pies | 42 900 |

- **Límite conocido**: Warp guarda 50 contactos candidatos por par con el heightfield; las tibias lo
  superan (aviso *overflow*). No alteró las trayectorias de arriba.
- **Error de Warp a recordar**: asignar en tupla (`q, qd = a[i], b[i]`) dentro de un `if` de un kernel
  provocaba accesos inválidos a memoria. Declarar antes `q = float(0.0)` y asignar una por línea.
- **El cuello de botella ya no es la física sino el controlador D**: es Python y planifica apoyos pata
  por pata (~150 ciclos/s por proceso).
