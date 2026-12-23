"""Todo lo ajustable del entorno, en un solo lugar. SI: m, s, rad, N."""
import numpy as np

DT = .02                                   # política a 50 Hz
HIST = 3                                   # observaciones apiladas: ayudan con la latencia
ESCALA = np.tile([.20, .40, .35], 6)       # rad por unidad de acción: cadera, fémur, rodilla
NOMINAL = np.tile([.98, 1.57, .98], 6)     # N·m sostenidos: STS3215, STS3250, STS3215

# Órdenes: velocidad lateral, de avance y de giro
VX, VY, WZ = .08, .04, .30
P_QUIETO = .15                             # fracción de órdenes "quédate quieto"
CAMBIO_ORDEN = 250                         # pasos entre órdenes (5 s)

# Marcha de referencia (acción 0 = esta marcha)
PASO, ALZA, AFUERA = .04, .02, .028

RECOMPENSAS = dict(
    vel=1.5, giro=.75, vivo=.5,            # premios
    nivel=-6., altura=-60., vz=-2., balanceo=-.05,
    accion=-.01, cambio=-.02,              # residuo pequeño y suave
    exceso=-.20, potencia=-.004,           # torque sobre el nominal, y energía
    impacto=-4., resbala=-1.,              # pisadas bruscas y pies que patinan
    vecinas=-.5,                           # dos patas vecinas que giran una hacia la otra
)
CAIDA = -20.                               # al caerse, una vez
SIGMA_V, SIGMA_W = .0025, .06              # ancho de los premios de seguimiento

# Aleatorización: (mín, máx). Los factores multiplican al valor del modelo
AZAR = dict(
    masa=(.95, 1.15), com=.010, kp=(.7, 1.3), damping=(.7, 1.4), frictionloss=(.5, 3.), armature=(.6, 1.5),
    friccion=(.4, 1.1),                    # valor absoluto, pie-piso
    pendiente=np.radians(8.),              # inclinación del piso, en cualquier dirección
    cero=np.radians(2.),                   # error de cero de cada servo
    retardo=(2, 10),                       # subpasos de 4 ms: 8 a 40 ms
)
RUIDO = dict(gyro=.10, grav=.03, q=np.radians(.5), dq=.30)
EMPUJE = 45.                               # N máximos, por 0,2 s. La referencia se cae desde 35: por debajo no hay nada que aprender
EMPUJE_CADA = 200                          # pasos entre empujes (4 s)

PPO = dict(
    num_timesteps=100_000_000, num_evals=20, episode_length=1000, num_envs=4096, batch_size=1024, num_minibatches=16,
    unroll_length=20, num_updates_per_batch=4, learning_rate=3e-4, entropy_cost=3e-3, discounting=.97, gae_lambda=.95,
    reward_scaling=1., clipping_epsilon=.2, max_grad_norm=1., normalize_observations=True, num_resets_per_eval=1,
)
RED_POLITICA, RED_VALOR = (256, 128, 64), (256, 256, 128)
