# Cangrejo robot: RL residual en GPU para terreno general

**Meta:** que el robot pase cualquier terreno que su cuerpo permita, también los que nunca vio.
**Línea base:** el clásico determinista ciego (`classic.py`, marcha automática).

## Idea: aprender correcciones, no caminar desde cero

La política no reemplaza al clásico: lo **corrige**. Con acción cero el robot *es* el clásico, y la red
arranca con salida casi cero, así que el entrenamiento empieza en la línea base. Acción (50 Hz, 4 por
pata, en espacio de pie): desplazar el aterrizaje ±7 cm en x e y, hasta 8 cm más de altura de paso, y
±3 cm de altura del pie. A diferencia del clásico, la política **ve** el terreno: 25 alturas alrededor
de donde va a pisar cada pata (con 5 mm de ruido).

## Piezas

| Archivo | Qué hace |
|---|---|
| `gpu_walker.py` | El clásico por lotes en PyTorch (los `if` por robot pasan a ser máscaras) |
| `check_gpu_walker.py` | Compara con el original ciclo a ciclo: error máx 2·10⁻⁴ rad en 10 000 ciclos |
| `terrain_bank.py` | Un mapa grande con parcelas: filas = dificultad, columnas = tipo |
| `gpu_env.py` | Observación, acción, recompensa y currículo |
| `gpu_ppo.py` | PPO; se lanza con `runs/entrenar.sh NOMBRE --steps 60e6` |
| `gpu_eval.py` | Examen por nivel y tipo |

## Cómo se mide la generalización

- **train**: mismos tipos que el entrenamiento, con parcelas generadas con otra semilla.
- **heldout**: tipos que la política **nunca ve** (ondas, baldosas, zanjas diagonales, pilares, crestas).
- Éxito = 20 s sin caer y al menos el 80 % del recorrido pedido, a 0.10 m/s. Los niveles 8 y 9 pueden
  estar más allá del límite físico: sirven para encontrarlo.

## Línea base (6 robots por casilla)

| | Éxito total | Más débil en |
|---|---|---|
| train | 56 % | zanjas 7 %, mezcla 22 %, escalera de bajada 38 % |
| heldout | 45 % | pilares 12 %, crestas 38 %, zanjas diagonales 40 % |

## Problema encontrado: contactos descartados en silencio

MuJoCo Warp admite 50 celdas candidatas por par con el heightmap, y la cápsula de la tibia abarca más.
En terreno difícil eran 1.4 millones de avisos en 8 s simulados de 1000 robots, con golpes de tibia que
no se registraban. Solución: 5 esferas sin masa por tibia solo para el terreno. Cero avisos y 1.7 veces
más rápido (16 500 frente a 9 900 pasos/s en los niveles 6-9).

## Ver el entrenamiento en vivo

`runs/ver_en_vivo.sh NOMBRE [--nivel 0-9] [--reservados]` abre el visor de MuJoCo con la última política
guardada (cada 100 iteraciones), un robot por terreno. Teclas: `N` siguiente robot, `C` alternar
política / clásico, `R` reiniciar.

El visor competía con el entrenamiento por la GPU. Física en Warp: lo dejaba casi parado; física en
CPU pero dibujo completo: 8 700 pasos/s; con el terreno dibujado a media resolución y sin sombras:
18 600, frente a ~20 000 sin visor.

## Límite físico del cuerpo (`physical_limits.py`)

Busca si existe ALGUNA secuencia de posturas y apoyos que cruce el terreno (alcance, límites
articulares, torque de rodilla < 70 % del bloqueo, equilibrio con una pata en el aire, torso y tibias sin
chocar). Es una cota **optimista**: apoyos perfectos, movimiento lento y de frente.

| Terreno | Límite del cuerpo | Nivel 9 del entrenamiento | Tope de la acción actual (estimado) |
|---|---|---|---|
| Zanja | ~32 cm (~28 con 2 cm de margen por borde) | 12 cm | ~14 cm (aterrizaje ±7 cm) |
| Escalón de subida | ~29 cm | 11 cm | ~12 cm (altura de paso 4 + 8 cm) |
| Escalón de bajada | ~29 cm | 11 cm | ~7 cm (búsqueda de suelo 4 + 3 cm) |
| Cresta de 6 cm de grosor | ~27 cm | 9 cm | ~12 cm |
| Pendiente | la fija la fricción: desliza a 39–44° en `check_physics` (la geometría da > 60°) | 30° | — |

Conclusión: todo el rango de entrenamiento es físicamente posible, y **lo que limita hoy es cuánto puede
corregir la política**, no el cuerpo. Para acercarse al límite hay que ampliar la acción (sobre todo la
bajada) y después subir la dificultad.

**Discrepancia por corregir**: en el entorno de GPU las pinzas no chocan con el terreno y van en postura
de reposo, a 9.4 cm del suelo. En escalones altos chocarían de verdad: hay que entrenar con la postura de
transporte.

## Resultado de `residual1` (49 M de pasos, ~45 min)

Examen con las pinzas chocando con el terreno (6 robots por casilla, 10 niveles). `*` = tipo nunca visto.

| Terreno | Clásico | Política |
|---|---|---|
| irregular | 90 % | 90 % |
| pendiente+ | 92 % | 98 % |
| pendiente- | 95 % | 97 % |
| escalera+ | 73 % | 98 % |
| escalera- | 38 % | 75 % |
| zanjas | 7 % | 85 % |
| bloques | 50 % | 83 % |
| pendiente rugosa | 100 % | 90 % |
| mezcla | 27 % | 85 % |
| ondas * | 77 % | 97 % |
| baldosas * | 55 % | 90 % |
| zanjas diagonales * | 45 % | 90 % |
| pilares * | 10 % | 18 % |
| crestas * | 43 % | 72 % |
| **Total tipos conocidos** | **64 %** | **89 %** |
| **Total nunca vistos** | **46 %** | **73 %** |

- Repetir el examen del clásico cambiando solo las pinzas dio 56 % y 64 %: la medida tiene varios puntos
  de ruido, así que diferencias menores a ~8 puntos no son concluyentes.
- **Más capaz, no más suave**: en los recorridos completados el jerk es algo mayor y la potencia sube
  entre un 50 y un 85 %. No es comparación directa (la política completa terrenos más difíciles).
- Se cayó al 87 % por un robot con simulación inestable (NaN): se consultaba el terreno en una
  posición inválida antes de reiniciarlo. Corregido y probado inyectando NaN a propósito.

## Ronda 2: más rango y más dificultad, y un incentivo perverso

`residual2` (config `v2`) amplía la acción, recoge las pinzas, sube la dificultad (nivel 9: zanja 17 cm,
escalón 16 cm) y endurecía los castigos por brusquedad. Se detuvo a los 24.6 M: caídas del 24 %, el doble
que la ronda 1 a la misma altura. Recompensa media por paso (niveles 3-8, sin contar caídas):

| | Caminar con ruido de exploración | Caminar sin ruido | Quieto | Caer (una vez) |
|---|---|---|---|---|
| `v2` | **-0.47** | +0.76 | +0.31 | -25 |
| `v2b` | +0.86 | +1.71 | +0.42 | -60 |

PPO optimiza lo que vive **con** el ruido. Si vivir da recompensa negativa, terminar el episodio es un
premio. Hay que comprobar siempre el orden *caminar > quieto > caer* con el ruido puesto.
`residual2b` sigue desde ese punto con la recompensa corregida. La suavidad se endurecerá después, en
una fase aparte y con poco ruido.

### Resultado de `residual2b` (24.6 M heredados + 70 M)

Con choque de pinzas, a 0.10 m/s. 4 robots por casilla (residual1 y clásico del examen normal: 6).

| Examen | Clásico | residual1 | residual2b |
|---|---|---|---|
| Normal, tipos conocidos | 64 % | 89 % | **93 %** |
| Normal, nunca vistos | 46 % | **73 %** | 69 % |
| Difícil, tipos conocidos | 51 % | 73 % | **86 %** |
| Difícil, nunca vistos | 30 % | 55 % | 56 % |
| Potencia en los éxitos (difícil, conocidos) | 6.9 W | 10.5 W | 13.7 W |

- **Subir la dificultad mejoró lo que entrena, no la generalización.** Los tipos nunca vistos quedaron
  igual (dentro del ruido). Para generalizar hace falta más VARIEDAD de terrenos, no más dureza.
- Gasta alrededor de un 30 % más que residual1.

Velocidad (examen normal, siempre 2 m de recorrido, sin reentrenar):

| | 0.10 m/s | 0.20 m/s | 0.30 m/s (nunca entrenada) |
|---|---|---|---|
| Tipos conocidos | 93 % | 93 % | 79 % |
| Nunca vistos | 69 % | 71 % | 54 % |
| Potencia | 13.4 W | 25.2 W | 32.0 W |

## Ronda 3: variedad (`residual3`, config `v3`)

Parte de `residual2b`. 22 columnas de terreno (13 nuevas: rocas, cráteres, baches, terrazas, facetas,
bloques girados, mesetas, escalera y zanjas variables, rampas combinadas y compuestos al azar), mapa
**regenerado cada ~6 M de pasos** para que no se pueda memorizar, y velocidades de 0.05 a 0.30 m/s. Los
cinco tipos del examen siguen fuera, y se evitaron parientes directos (zanjas giradas, vallas finas,
rejillas). Pregunta a responder: ¿sube el 56 % en los tipos nunca vistos del examen difícil?

### Resultado de `residual3`: la variedad era lo que faltaba

| Examen | Clásico | residual1 | residual2b | residual3 |
|---|---|---|---|---|
| Difícil, conocidos | 51 % | 73 % | 86 % | **92 %** |
| Difícil, nunca vistos | 30 % | 55 % | 56 % | **68 %** |
| Normal, nunca vistos | 46 % | 73 % | 69 % | **81 %** |
| Potencia en los éxitos (difícil, conocidos) | 6.9 W | 10.5 W | 13.7 W | 18.6 W |

Pendiente: el gasto creció en cada ronda.
