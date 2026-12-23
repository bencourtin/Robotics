# Hexápodo v24 con nuestro PPO

El robot, su marcha de referencia y sus ajustes viven en `src/robot_learning/crab/hexapodo_v24_rl/` y no se
modifican ni se copian. `v24_env.py` los importa y pasa los datos de JAX a PyTorch por la memoria de la GPU.

    runs/entrenar.sh NOMBRE --cfg v24 --steps 100e6          # usa .venv-v24
    cd src/robot_learning/crab/hexapodo_v24_rl
    ../../../../.venv-v24/bin/python evaluar.py ../../../../checkpoints/crab/NOMBRE/politica.npz [--ver]

Cada punto de control guarda `last.pt` (seguir entrenando), `politica.npz` (evaluar y robot real) y `config.py`.

## Diferencias con el robot anterior
- Acción: 18 ángulos sobre un trípode fijo (antes 24 ajustes del pie sobre el clásico).
- La política ve solo lo medible (198); el crítico ve además fricción, empuje, masas... (140).
- Para usar `gpu_walker` con el v24 (segunda etapa): signos (1, -1, -1) y restar 0.51° (`DESVIO`) en la rodilla.
- El robot real llevará sensores de contacto en los pies; la observación actual todavía no los incluye.

## Medido
- Traspaso JAX-PyTorch exacto; política exportada = PyTorch (2e-8). ~24 000 pasos/s y < 5 GB con 4096 robots.
- Ruido de exploración contra premio por paso (x1000), acción media cero:

| Ruido | Premio | Término `exceso` |
|---|---|---|
| 0 | +44.6 | -1.0 |
| 0.05 | +34.2 | -3.9 |
| 0.10 | +10.5 | -17.8 |
| 0.15 (el de train.py) | **-12.2** | -34.6 |

Con el ruido inicial caminar da premio negativo. Pasa igual en el entorno original, sin nuestro adaptador.

Por eso `V24` empieza con ruido **0.07**. Ensayo de 5M (`v24_ensayo2`): premio de +0.026 a +0.030, estable; en
`evaluar.py` sale igual que la referencia (aún no aguanta los empujes de 35-40 N). Corrida larga: `v24a` (100M).

## `v24a`: 56M pasos, detenida (2026-12-23)
El premio se estancó (0.037 a los 21M, 0.0385 a los 53M) y **no supera a la referencia**: se cae igual con 35-40 N y el
fémur en plano sube de 1.65 a 2.18 N·m. Avanza mejor sobre bloques (45 contra 39 mm/s).

`v24_push_exam.py` (24 momentos del paso; `evaluar.py` empuja siempre en el mismo), % de caídas:

| | Adelante 25 | 30 | 35 | 40 | Atrás 25 | 30 | 35 | 40 | Lateral hasta 45 |
|---|---|---|---|---|---|---|---|---|---|
| Referencia | 0 | 75 | 100 | 100 | 0 | 29 | 75 | 100 | 0 |
| `v24a` | 0 | 96 | 100 | 100 | 0 | 17 | 88 | 100 | 0 |

## ¿Qué empujes puede resistir este cuerpo?
`v24_push_limit.py` busca la mejor reacción posible conociendo el empuje (cota superior). Casos salvados de 4:

| Empuje | Referencia | Mejor, con el rango de la política | Mejor, con todo el rango de los servos |
|---|---|---|---|
| Adelante 35 N | 0 | 4 | sin medir |
| Adelante 40 N | 0 | 4 | 4 |
| Adelante 45 N | 0 | 0 | 2 |
| Atrás 40 N | 0 | 4 | 4 |
| Atrás 45 N | 0 | 4 | 4 |
| Atrás 50 N | 0 | 0 | 2 |

Repetidas en MuJoCo normal, las de 40 N aguantan 8 de 8 y las de 45 N hacia atrás, 3 de 4. Con 30 ms de latencia en
vez de 20, las de 40 N hacia adelante fallan (son secuencias fijas, calculadas para 20 ms). Que la búsqueda no
encuentre solución no prueba que no exista.

Conclusión: 35-40 N es alcanzable sin ampliar la acción. El problema es de aprendizaje, no del cuerpo.
