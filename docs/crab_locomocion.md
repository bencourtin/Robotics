# Cangrejo robot: modelo y locomoción

Proyecto paralelo a las etapas de imitación: un robot tipo cangrejo con **6 patas para
caminar y 2 brazos con pinza**, primero solo en simulación (MuJoCo). Referencia visual:
render "EX-06 Terrain Explorer" (cuerpo voluminoso, patas en arco, pinzas delanteras).

Código: `src/robot_learning/crab/`

| Archivo | Qué hace |
|---|---|
| `model.py` | Genera el MJCF desde Python (parámetros arriba del archivo) |
| `check.py` | Lo deja de pie 3 s y guarda `runs/crab_stand.png` |
| `servo.py` | Modelo de servo: PD a 500 Hz + curva torque-velocidad; `place_standing` |
| `check_physics.py` | Pruebas físicas: masas, estática, caída, pendiente, servo, colisiones, sensores |
| `kinematics.py` | FK/IK analíticas de patas y garras + compensación de gravedad |
| `check_kinematics.py` | Valida FK/IK, alcance, distancia entre pies y prueba dinámica |
| `stability.py` | Polígono de apoyo y margen de estabilidad estática (SSM) |
| `gait.py` | Marchas trípode / tetrápodo / onda como desfases de fase |
| `classic.py` | Controlador clásico: trayectorias, contacto, nivelación, feedforward |
| `eval_gait_switch.py` | Cambio de marcha automático vs. marchas fijas con un perfil de velocidad |
| `eval_classic.py` | Compara las 3 marchas en plano e irregular (en paralelo) |
| `env.py` | Entorno Gymnasium de locomoción con comando de velocidad |
| `train.py` | PPO (stable-baselines3) con 20 entornos en paralelo |
| `play.py` | Visor interactivo o video `.mp4` de la política |
| `eval.py` | Tabla de velocidad pedida vs. lograda para varios comandos |

## 1. El modelo

- **Torso**: caja de 40 × 28 × 10 cm, 3 kg. La cabeza de cámaras, el lidar y la antena son
  geometrías solo visuales (`contype=0 conaffinity=0`): no chocan ni pesan.
- **Patas** (3 por lado, 3 articulaciones cada una):
  - `hip`: guiñada (eje z), mueve la pata hacia delante o atrás.
  - `knee1` (fémur) y `knee2` (tibia): cabeceo (eje y).
  - La postura de pie tiene el fémur **subiendo** (−0.6 rad) y la tibia bajando casi vertical:
    eso da el arco con la rodilla alta del render.
  - Truco: cada pata se escribe en su marco local apuntando a +x, y se rota ±90° para ponerla
    a un lado. Así una sola función sirve para las 6.
- **Brazos**: hombro (guiñada + cabeceo), codo, muñeca y pinza de dos mandíbulas. Las dos
  mandíbulas se mueven con un solo actuador sobre un **tendón fijo** cuya longitud es
  `qA − qB`: al pedir más longitud, se abren las dos a la vez.
- **Actuadores**: todos de tipo `position` (PD interno): `torque = kp·(q* − q) − kv·q̇`.
  La política da ángulos objetivo, no torques. Es más fácil de aprender y es lo que hacen
  los robots reales con servos.
- Peso total: 10.2 kg. Se sostiene con el torso a 0.205 m e inclinación ~2°.

**Error que hubo:** el MJCF usa `<compiler angle="radian"/>`, así que los `euler` van en
radianes. La primera versión ponía `90` creyendo que eran grados y las patas quedaban
torcidas (el robot se volcaba 37°).

## 1a. Modelado físico (valores típicos, sin hardware real)

### Presupuesto de masas (8.25 kg)

| Parte | Masa | Qué incluye |
|---|---|---|
| Torso | 3.92 kg | chasis 0.9, batería 1.0 (abajo), electrónica 0.4, cámara + lidar 0.3, 8 servos fijos al chasis (6 caderas + 2 guiñadas de hombro) |
| Patas (6) | 3.18 kg | por pata: 2 servos de 165 g (rodillas) + estructura 0.2 kg |
| Brazos (2) | 1.15 kg | por brazo: servo de hombro 165 g, codo y muñeca 80 g, pinza 60 g + estructura |

Cada servo es una **masa concentrada en su articulación** (caja pequeña sin colisión), y cada
uno pertenece al cuerpo *padre* de la articulación que mueve. Así las inercias que calcula
MuJoCo salen de una distribución realista y no de densidad uniforme.

Resultado: **centro de masas 5.7 cm por delante** del centro del torso (por los brazos). Por eso
las patas delanteras cargan más (20 N) que las traseras (8 N), y el robot vuelca antes cuesta
abajo hacia delante.

### Servos (`servo.py`)

Un servo real tiene un motor DC, una reductora y un lazo de posición interno. El modelo:

- `tau = kp·(q* − q) − kd·q̇ + tau_ff`, recalculado en cada paso de física (500 Hz).
- **Curva torque-velocidad** de un motor DC limitado por voltaje: `tau_max(ω) = tau_stall·(1 − ω/ω0)`.
  A la velocidad en vacío ya no queda torque para acelerar.
- En el MJCF: inercia del rotor reflejada (`armature`), fricción seca (`frictionloss`) y viscosa (`damping`).

| Servo | Torque de bloqueo | Velocidad en vacío | kp / kd | Masa |
|---|---|---|---|---|
| Grande (caderas, rodillas, hombros) | 10 N·m | 6 rad/s | 60 / 2 | 165 g |
| Pequeño (codo, muñeca) | 4 N·m | 7 rad/s | 30 / 1 | 80 g |
| Pinza (sobre el tendón) | 2 N·m | 8 rad/s | 20 / 0.5 | 60 g |

Los actuadores del MJCF pasaron a ser `motor` (torque). `stand_ctrl()` ahora devuelve objetivos
de **posición** que van a `Servos.step()`, no el `ctrl` de MuJoCo.

### Contacto y sensores

- Pies y mandíbulas de **goma** (μ = 1.2 con fricción torsional, `condim=4`), estructura de
  aluminio (μ = 0.5), suelo μ = 0.8. MuJoCo usa el máximo de los dos materiales.
- `cone="elliptic" impratio="100"`: sin esto el contacto blando de MuJoCo **repta** (*creep*):
  los pies se deslizaban 6 mm/s en una pendiente de 10° aunque la fricción sobraba (a 45°:
  185 mm/s → 0.2 mm/s). Cuesta un 25 % de velocidad de simulación.
- Sensores (92): IMU (orientación, giróscopo, acelerómetro, velocidad), posición, velocidad y
  torque de cada articulación, y fuerza normal (`touch`) en cada pie.

### Validación (`check_physics.py`)

| Prueba | Resultado | Esperado |
|---|---|---|
| Σ fuerza en los pies (de pie) | 82.1 N | m·g = 81.0 N ✓ (+1.4 %) |
| Torques de pie | rodillas 7–10 % del bloqueo | holgado ✓ |
| τ medido vs. `g(q) − Jᵀ·F` con nuestra cinemática | diferencia 0.14 N·m | ≈ fricción seca (0.10) ✓ |
| Caída con los pies 19 cm arriba | se asienta en 0.26 s, sin rebote, 10.8 mm de penetración en el impacto (0.5 mm en reposo) | estable ✓ |
| Pendiente hacia delante | **vuelca a 33°** | 36° por geometría ✓ (la flexión adelanta el CoM) |
| Pendiente hacia atrás / lado | desliza a 44° / 39° | atan(μ) = 50° (desliza antes porque los pies cuesta arriba se descargan) |
| Escalón del servo de cadera | subida 70–150 ms, sin sobrepaso, vel. máx 5.6 rad/s | por debajo de ω0 = 6 ✓ |
| Autocolisiones de pie | ninguna | ✓ |
| IMU / encoders | error ~1e-16 / ~1e-5 | ✓ |

### Lecciones

1. **Un hexápodo es estáticamente indeterminado** (6 apoyos, infinitos repartos de fuerza). Si
   se arranca con otra postura y los servos la corrigen con los pies en el suelo, los pies se
   arrastran y la fricción "traba" fuerzas internas: hacía falta un **63 %** del torque de
   bloqueo solo para estar de pie, frente a 10 % apoyándolo bien (`place_standing`). En la
   marcha clásica habrá que cuidar el reparto de fuerzas al apoyar las patas.
2. **Validar el detector antes que el resultado**: el primer "desliza a 15°" medía la flexión
   de las patas (el torso se desplaza aunque los pies no se muevan). Después medía *creep*
   numérico. Solo al medir los pies, y con el contacto corregido, apareció la física real.
3. **Las garras se traban en el suelo** si se va directo de un punto de agarre a otro: hay que
   levantar entre puntos (planificación de trayectoria).

**Costo:** el entorno de RL bajó de ~2700 a ~1000 pasos/s por env (servo en Python + cono
elíptico). Se puede optimizar más adelante.

## 1b. Cinemática directa e inversa (FK/IK)

Ambas cadenas (pata y brazo) tienen la misma estructura: una **guiñada** (eje z) orienta un
plano vertical, y dentro de él hay un **brazo plano de 2 eslabones** con articulaciones de
cabeceo. Por eso la IK es analítica (sin iteraciones):

- **Pata** (cadera, fémur, tibia): `cadera = atan2(y, x)` en el marco de la pata; luego la
  ley de los cosenos para fémur y tibia, eligiendo la solución de **rodilla arriba**.
- **Brazo** (guiñada, hombro, codo, muñeca): tiene una articulación más, que se usa para fijar
  el **ángulo de ataque** de la garra (90° = vertical, para agarrar desde arriba). Truco: con
  la orientación fija, la posición de la muñeca queda determinada (se retrocede la longitud
  de la garra) y vuelve a ser un brazo de 2 eslabones.
- Todo en el **marco del torso**: un controlador de marcha piensa en "pie 4 cm adelante",
  no en coordenadas del mundo.

### Validación (`check_kinematics.py`)

| Prueba | Resultado |
|---|---|
| FK analítica vs. MuJoCo (500 config.) | error ~2e-16 m (exacta) |
| IK → FK ida y vuelta | error ~1e-16 m |
| Trayectorias de paso, 16 direcciones | pasos de hasta 16 cm con 6 cm de levante ✓ |
| Distancia entre pies vecinos (trípode) | ✓ hasta pasos de 12 cm (8.2 cm de separación) |
| Garra: agarrar en el suelo | zona de 30–45 cm delante y ±10 cm de ancho ✓ (salvo esquinas cercanas x=0.30, y=±0.10) |
| Prueba dinámica, pata levantada | error 0.2 cm |
| Prueba dinámica, garras (con servos) | 0.3 cm sin compensación → **~0.0 cm con compensación de gravedad** |

### Problemas encontrados y corregidos

1. **Tibia al límite:** la postura de pie (2.1 rad) estaba cerca del límite (2.6) y al recoger
   el pie se salía. Límite → 2.9.
2. **Levantar el pie solo 5 cm:** lo limitaba el fémur (−1.3 rad). Límite → −1.6 (~7 cm).
3. **Pies vecinos chocando:** con todas las patas rectas hacia el lado, los pies vecinos están
   a 11 cm y en trípode (contrafase) chocaban con pasos de más de ~6 cm. Solución: **abanico**
   (`LEG_SPLAY`): patas delanteras abiertas 0.6 rad hacia delante, traseras hacia atrás, como
   en los hexápodos reales y en el render.
4. **Brazo chocando con el torso** al girar hacia dentro: el hombro se adelantó 1.5 cm.
5. **Garra "sin llegar" al suelo:** no era el control, era el objetivo: con la garra vertical y el
   punto de agarre a 2.5 cm, las puntas de las mandíbulas (3.5 cm más abajo) se clavaban en el
   suelo. El punto de agarre debe estar a ≥5 cm del suelo (agarrar el cubo por su parte alta).
6. **Hombro no podía subir** la garra a la altura del torso: límite de cabeceo −1.3 → −1.9.
7. **Error estacionario del PD frente a la gravedad:** un PD solo genera torque si hay error,
   así que el brazo queda "caído" `tau_g/kp`. **Compensación de gravedad** (feedforward):
   pedir `q* + tau_g/kp`, con `tau_g` = `data.qfrc_bias`. Bajó el error de 0.8 a 0.1–0.2 cm.

**Fuera de alcance (aceptado por ahora):** llevar la garra justo delante de la cámara o por
encima del torso.

> Ojo: estos cambios de geometría invalidan el piloto 1 de RL (se entrenó con el modelo anterior).

## 1c. Locomoción clásica (sin aprendizaje)

### Las marchas

Cada pata tiene un reloj de fase φ = (t/T + desfase) mod 1; vuela si φ < 1 − β.

| Marcha | Patas en el aire | β | Periodo | Vel. máx | Grupos |
|---|---|---|---|---|---|
| Trípode | 3 | 1/2 | 0.8 s | 0.30 m/s | (L0, R1, L2) y (R0, L1, R2) |
| Tetrápodo | 2 | 2/3 | 1.2 s | 0.15 m/s | pares diagonales (R0, L2), (R1, L0), (R2, L1) |
| Onda | 1 | 5/6 | 2.4 s | 0.06 m/s | una por vez, de atrás hacia delante |

Todas usan el mismo **tiempo de vuelo** (0.4 s, lo que el servo tarda en mover la pata sin
saturar) y el mismo **paso máximo** (12 cm, validado en la cinemática). La velocidad máxima
sale de ahí: `paso / tiempo de apoyo`. Más patas apoyadas = más estable pero más lento.

### El controlador (`classic.py`, 100 Hz)

1. **Apoyo**: el pie se mueve a `−(v + ω × p)` en el marco del torso, integrado en cada ciclo:
   queda quieto respecto al suelo. Con eso, el mismo código sirve para avanzar, ir de lado,
   diagonal y girar.
2. **Vuelo**: curva de Hermite desde el despegue hasta `p_nominal + u/2`, con altura de paso.
3. **Contacto** (sensores touch): contacto temprano → el pie se queda (obstáculo); tardío →
   sigue bajando (hueco); pie apoyado sin carga → baja despacio.
4. **CoM centrado**: los pies nominales se adelantan 5.7 cm para que el CoM quede en el centro
   del polígono de apoyo.
5. **Nivelación** con la IMU (control integral sobre alabeo y cabeceo).
6. **Regulación de altura**: devuelve la altura media de los pies apoyados a la nominal.
7. **IK** → objetivos articulares + **velocidad objetivo** (feedforward) → servos.
8. **Feedforward de carga**: `τ_ff = g(q) − Jᵀ·F` con la fuerza del sensor de cada pie.

### Resultados (`eval_classic.py`, 12–20 s por prueba)

Ninguna caída, margen de estabilidad planificado siempre positivo.

| Marcha | Prueba | Seguimiento | SSM mín / medio | CoT | Deslizamiento |
|---|---|---|---|---|---|
| Trípode | adelante 0.24 m/s | 98 % | 4.6 / 8.4 cm | **0.51** | 3.7 % |
| Trípode | lateral 0.24 m/s | 93 % (se pasa un 5 %) | 7.2 / 9.4 cm | 0.58 | 2.9 % |
| Trípode | giro 0.73 rad/s | 98 % | 8.9 / 9.4 cm | — | 1.7 % |
| Tetrápodo | adelante 0.12 m/s | 100 % | 7.0 / 10.9 cm | 0.59 | 1.3 % |
| Onda | adelante 0.048 m/s | 99 % | 6.1 / 12.7 cm | 0.74 | 0.4 % |
| **A igual velocidad (0.05 m/s)** | trípode / tetrápodo / onda | 97 / 99 / 99 % | medio 9.5 / 10.4 / 12.6 cm | **1.13 / 0.85 / 0.72** | 1.0 / 0.5 / 0.5 % |

(CoT = costo de transporte = potencia mecánica / (m·g·v); menor es más eficiente.)

**Terreno irregular** (baldosas de hasta 3 cm, 0.05 m/s):

| Marcha | Control de contacto | Seguimiento | Inclinación | Tiempo con <3 pies cargados | CoT |
|---|---|---|---|---|---|
| Trípode | sí / no | 94 / 87 % | 0.6° / 2.2° | 7 / 28 % | 1.85 / 2.61 |
| Tetrápodo | sí / no | 97 / 88 % | 0.4° / 2.5° | 2 / 42 % | 1.33 / 1.75 |
| Onda | sí / no | 99 / 90 % | 0.3° / 3.2° | 0.4 / 50 % | 0.93 / 1.41 |

### Conclusiones

- **Cada marcha tiene su rango**: a baja velocidad la onda es la más eficiente y la más estable;
  a alta velocidad solo el trípode llega (y su CoT baja a 0.51). Es exactamente lo que hacen los
  insectos: cambiar de marcha con la velocidad. Siguiente mejora natural: **cambio de marcha
  automático** según el comando.
- **El control de contacto vale la pena en terreno irregular**: sin él, los pies quedan colgando
  (hasta 50 % del tiempo con menos de 3 pies cargando), el cuerpo se inclina 2–3° y se pierde
  10 % de velocidad.
- **Lateral se pasa un 5 %** en las tres marchas: pendiente de investigar.

### Cambio de marcha automático (`gait="auto"`)

**Cómo cambiar de marcha sin tropezar.** No sirve cambiar los desfases de golpe: las patas
saltarían de fase a mitad de un paso. Se usan **osciladores de fase acoplados** (como los CPG,
los generadores centrales de patrones de los animales):

- Cada pata tiene su propia fase φᵢ y sigue a un reloj de referencia con su desfase objetivo:
  `dφᵢ/dt = (1/T)·(1 + clip(K·errorᵢ, ±30 %))`. Al cambiar de marcha, cada pata se acelera o
  frena un poco hasta alcanzar el nuevo desfase (1–2 ciclos).
- β cambia gradualmente (0.5 por segundo) y el periodo sale de β con el tiempo de vuelo fijo.
- **Permiso de despegue**: una pata solo se levanta si las que quedan apoyadas forman un
  polígono con margen ≥ 3 cm alrededor del CoM; si no, su oscilador se retiene. Sin esto,
  durante el reajuste de fases llegaba a haber menos de 3 patas apoyadas (margen negativo).

**Elección de la marcha**, según la velocidad que necesitan los pies `máx |v + ω × p|` (incluye el
giro), con **histéresis** para no oscilar: sube al superar el 85 % de la velocidad máxima de la
marcha actual, baja por debajo del 70 % de la máxima de la marcha más lenta. Se decide con el
comando objetivo (no el de la rampa), así la transición empieza en cuanto cambia el pedido.

| Cambio | Banda de velocidad de los pies |
|---|---|
| onda ↔ tetrápodo | 0.042–0.051 m/s |
| tetrápodo ↔ trípode | 0.105–0.128 m/s |

**Resultados** (perfil de 42 s: lento → medio → rápido → medio → lento → lateral → giro → lento):

| | Error medio | SSM mín | Energía | CoT | Caídas |
|---|---|---|---|---|---|
| **auto** | **0.016 m/s** | 0.8 cm | **242 J** | **0.69** | no |
| trípode fijo | 0.016 m/s | 4.1 cm | 257 J | 0.73 | no |
| tetrápodo fijo | 0.029 m/s (satura) | 5.5 cm | 215 J | 0.78 | no |
| onda fija | 0.065 m/s (satura) | 5.2 cm | 126 J | 0.86 | no |

Potencia media por tramo:

| Tramo | auto | trípode | tetrápodo | onda |
|---|---|---|---|---|
| lento (0.03 m/s) | **2.45 W** | 4.10 W | 3.16 W | 2.23 W |
| medio (0.10 m/s) | 5.40 W | 5.56 W | 5.08 W | 3.79 W (no llega) |
| rápido / lateral / giro | 8.86 W | 8.55 W | 7.04 W (no llega) | 3.26 W (no llega) |

El modo auto **sigue el comando tan bien como el trípode** (la única marcha fija que llega a
todo el perfil) y **gasta un 40 % menos en los tramos lentos**. 6 cambios en 42 s, uno por
tramo, sin oscilar. El margen mínimo (0.8 cm) aparece en el cambio tetrápodo → trípode:
positivo, pero justo; subir `SSM_LIFT` lo haría más conservador a costa de algo de retraso.

**Problemas en el camino:**
1. Primera versión sin permiso de despegue: margen **negativo** en casi todos los cambios.
2. El modo auto se retrasaba más que el trípode fijo (error 0.021 frente a 0.016): decidía con
   el comando de la rampa y β cambiaba despacio. Decidir con el comando objetivo y β más
   rápido lo dejó igual que el trípode.
3. Con el umbral de bajada al 65 %, a 0.10 m/s usaba tetrápodo al subir y trípode al bajar
   (0.10 caía dentro de la banda de histéresis); al 70 % usa tetrápodo en ambos sentidos.

Video: `runs/clasico_auto_perfil.mp4` (con la marcha activa escrita en pantalla).
Gráfico: `runs/clasico_auto_perfil.png`.

### Problemas encontrados en el camino

1. **Pies colgando y "trinquete"** (6 apoyos = reparto de carga indeterminado): la búsqueda de
   suelo hacía que unos pies bajaran de más y otros quedaran sin carga. Solución: regulación de
   la altura media + los pies sin carga siguen bajando.
2. **El trípode lograba solo el 84 % de la velocidad**, sin deslizar. Se probó, en este orden:
   - Feedforward de velocidad en el servo (`kd·(q̇* − q̇)`): ayudó a tetrápodo y onda.
   - Anticipar el objetivo: **empeoró** (amplifica los saltos de velocidad, los pies deslizan).
   - Trayectoria de vuelo con *ground speed matching*: sin efecto en este caso.
   - Diagnóstico con servos más rígidos (kp 60 → 400): 84 → 97 %. Era la **flexibilidad** del
     PD bajo carga (3 patas sosteniendo 81 N).
   - Solución realista: **feedforward de carga** con la fuerza medida → 98–100 % en las tres.

> **Histórico.** Desde aquí se describe el primer RL (piloto en CPU, con un modelo anterior del robot).
> Ese código se retiró; está en el commit `5ed07b9`. El RL actual está en `crab_rl_gpu.md`.

## 2. El entorno de locomoción

Enfoque estilo *legged_gym*: en cada episodio se sortea un **comando** `(vx, vy, wz)`
(adelante, lateral, giro) y la política aprende a seguir cualquiera. Así luego se puede
manejar con un joystick sin reentrenar.

- **Acción** (18): desplazamiento de ±0.4 rad sobre la postura de pie, para las patas.
  Los brazos quedan fijos.
- **Control a 50 Hz**: cada acción se mantiene 10 pasos de física de 2 ms.
- **Observación** (75): altura, gravedad en el marco del cuerpo (dice la inclinación),
  velocidades lineal y angular del cuerpo, ángulos y velocidades de las patas, acción
  anterior, comando, reloj de marcha (sin/cos con periodo de 0.6 s) y contactos de los 6 pies.
- **Recompensa**:
  - Seguir el comando: `exp(−error²/σ²)` para la velocidad plana y para el giro. Vale 1 si es
    perfecto y baja suave con el error (no explota como un error cuadrático).
  - Penalizaciones de estilo: rebote vertical, balanceo, inclinación, cambios bruscos de
    acción, torque (energía) y apartarse de la altura de 0.20 m.
  - Caída: −5 y fin del episodio (torso bajo 0.10 m, inclinado >53° o tocando el suelo).

**Por qué debería ser más fácil que el humanoide:** con 6 patas el cuerpo es estáticamente
estable (siempre puede tener 3 pies apoyados formando un triángulo). El humanoide de la
etapa 2 tenía que aprender a no caerse antes de aprender a caminar; el cangrejo empieza
sin caerse.

## 3. Entrenamiento

```bash
uv run python -m robot_learning.crab.train --steps 3000000 --name pilot1
uv run python -m robot_learning.crab.eval --policy checkpoints/crab/pilot1/final.zip
uv run python -m robot_learning.crab.play --policy checkpoints/crab/pilot1/final.zip --cmd 0 0.2 0
```

Velocidad: ~6500 pasos/s con 20 entornos en CPU.

## Resultados

### Piloto 1 (3M pasos, ~8 min)

Nunca se cae. Recompensa por paso 0.3 → 0.9. Evaluación (10 s por comando):

| comando (vx, vy, wz) | logrado | error |
|---|---|---|
| quieto | (−0.02, 0.00, 0.01) | 0.02 |
| adelante 0.2 | (0.19, 0.00, **−0.24**) | 0.24 |
| atrás 0.2 | (−0.22, −0.02, 0.01) | 0.03 |
| izquierda 0.2 | (0.00, 0.18, **−0.12**) | 0.13 |
| derecha 0.2 | (−0.01, −0.21, 0.05) | 0.05 |
| giro 0.5 rad/s | (−0.02, −0.02, **0.15**) | 0.35 |
| diagonal | (0.15, 0.17, 0.09) | 0.09 |

Las velocidades lineales las sigue bien en todas las direcciones. Los fallos son de **giro**:
el giro puro llega solo a 0.15 de 0.5 rad/s, y al avanzar se desvía girando. Causa probable:
la recompensa de giro pesa poco (0.5 vs 1.0) y su σ² = 0.05 es tolerante; con más pasos y
más peso al giro debería mejorar.
