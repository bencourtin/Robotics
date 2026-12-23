# Hexápodo v24: entorno de entrenamiento (MJX + Brax PPO)

El robot aprende a seguir una orden de velocidad (avance, lateral y giro), resistir empujes y caminar en pendientes de hasta 8°.

**La acción es una corrección sobre una marcha en trípode de referencia.** Con acción cero el robot ya camina, así que PPO no parte desde cero: aprende a sostener el equilibrio y a abrir los pies cuando lo empujan.

## Instalar (Linux con GPU NVIDIA)
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python probar.py                       # 1 a 3 min: comprueba entorno, red y coherencia JAX-NumPy
```

## Usar
```
python train.py --pasos 5e6 --evals 5          # ensayo corto antes de la corrida larga
python train.py                                # 100 M de pasos, 4096 robots
python evaluar.py salida/politica.npz          # compara la política con la referencia, en MuJoCo normal
python evaluar.py salida/politica.npz --ver    # visor
```
Si falta memoria: `--envs 2048 --lote 512`. `lote x minilotes` debe ser múltiplo de `envs`. Para seguir una corrida: `--desde salida/politica.pkl`.

## Archivos
| Archivo | Qué tiene |
|---|---|
| `config.py` | Recompensas, aleatorización, empujes y PPO. **Es lo que vas a ajustar** |
| `control.py` | Marcha de referencia, observación, acción y política en NumPy, sin JAX |
| `env.py` | Física, premios y sorteo de parámetros |
| `train.py` / `evaluar.py` / `probar.py` | Entrenar, comparar y comprobar |
| `robot/` | El modelo v24 |

## Qué ve y qué hace la política
- **Observación (198):** tres lecturas seguidas de 66 valores: giroscopio, gravedad, orden, ángulos, velocidades de los servos, última acción y fase de la marcha. Todo existe en el robot real.
- **El crítico (140)** ve además velocidad real, fricción, empuje, retardo y errores de cero. Solo se usa al entrenar.
- **Acción (18):** hasta ±0,20 rad en cadera, ±0,40 en fémur y ±0,35 en rodilla, a 50 Hz, recortada a los límites del CAD.

## Qué se aleatoriza
Masa y centro de masa, ganancia, fricción e inercia de los servos, agarre del piso, pendiente, error de cero de ±2°, latencia de 8 a 40 ms, ruido de sensores y empujes de hasta 45 N por 0,2 s. Cada robot simulado conserva sus valores hasta la siguiente evaluación.

## Cómo saber si va bien
En `evaluar.py` la política debe caerse menos que la referencia en los empujes **sin** perder avance ni subir el torque en plano. Si no:
| Síntoma | Ajuste en `config.py` |
|---|---|
| Tiembla o corrige de más | Baja `cambio` y `accion` (más negativos) |
| No se atreve a abrir los pies | Acerca `accion` a 0 o sube `EMPUJE` |
| Fémures sobre 1,57 N·m sostenidos | `exceso` más negativo |
| Se queda quieto | Sube `vel` o el ancho `SIGMA_V` |

## Límites
- **Terreno:** solo piso plano y pendientes. Los bloques se prueban en `evaluar.py`, pero no se entrenan; son la etapa siguiente.
- **Choques entre patas:** el modelo no los simula. `vecinas` penaliza acercarlas, sin garantizar que no se toquen.
- **Calor, juego mecánico y caída de voltaje:** no se simulan. `exceso` solo penaliza el torque sobre el nominal.
- **Servos y fricción:** son valores estimados. Mide un servo real y corrige `robot/*.xml` y `AZAR` antes de confiar en una política.
- **Robot real:** prueba primero colgado, con torque limitado y la parada de emergencia a mano. Pide que alguien calificado revise el diseño y la parte eléctrica.
