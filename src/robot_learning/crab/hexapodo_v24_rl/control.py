"""Marcha de referencia, observación y acción. Las mismas funciones sirven en JAX (entrenar) y NumPy (evaluar, robot real):
el primer argumento `xp` es jax.numpy o numpy. Orden de patas: FL, ML, RL, FR, MR, RR; de servos: yaw, femur, knee."""
import numpy as np
import config as C

COXA, FEMUR, TIBIA, DESVIO = .042, .072, .1728120, np.radians(.50852)
CADERA = np.array([[.046, .063], [-.004, .074], [-.054, .063], [.046, -.063], [-.004, -.074], [-.054, -.063]])
RUMBO = np.radians([50., 90., 132., -50., -90., -132.])
DESFASE = np.array([0., .5, 0., .5, 0., .5])
BASE = np.tile(np.radians([0., 20., -113.]), 6)
BAJO, ALTO = np.tile(np.radians([-18., -40., -120.]), 6), np.tile(np.radians([18., 60., -68.]), 6)
_u = COXA + FEMUR * np.cos(np.radians(20)) + TIBIA * np.cos(np.radians(-93) + DESVIO)
PIE0 = np.stack([CADERA[:, 0] + _u * np.cos(RUMBO), CADERA[:, 1] + _u * np.sin(RUMBO),
                 np.full(6, FEMUR * np.sin(np.radians(20)) + TIBIA * np.sin(np.radians(-93) + DESVIO))], 1)
OBS = 3 + 3 + 3 + 18 + 18 + 18 + 3


def avanzar_fase(xp, fase, amp, orden):
    """fase en [0, 1); amp sube a 1 al caminar y baja a 0 al detenerse."""
    rapidez = xp.sqrt(orden[0] ** 2 + orden[1] ** 2) + .17 * xp.abs(orden[2])
    anda = rapidez > .005
    amp = xp.clip(amp + xp.where(anda, .04, -.04), 0., 1.)
    ritmo = xp.where(anda, xp.maximum(rapidez, .03), xp.where(amp > 0, .03, 0.))
    return (fase + ritmo * C.DT / (2 * C.PASO)) % 1., amp


def referencia(xp, fase, amp, orden):
    """Ángulos de los 18 servos para la marcha en trípode que sigue la orden (vx, vy, wz)."""
    rapidez = xp.maximum(xp.sqrt(orden[0] ** 2 + orden[1] ** 2) + .17 * xp.abs(orden[2]), .03)
    q = (fase + DESFASE) % 1.
    w = xp.clip(2 * q - 1, 0., 1.)
    s = amp * xp.where(q < .5, .5 - 2 * q, -.5 + w - xp.sin(2 * np.pi * w) / (2 * np.pi))
    h = amp * xp.where(q < .5, 0., xp.sin(np.pi * w) ** 2)
    a = s * orden[2] * C.PASO / rapidez
    x = PIE0[:, 0] * xp.cos(a) - PIE0[:, 1] * xp.sin(a) + s * orden[0] * C.PASO / rapidez - CADERA[:, 0]
    y = PIE0[:, 0] * xp.sin(a) + PIE0[:, 1] * xp.cos(a) + s * orden[1] * C.PASO / rapidez - CADERA[:, 1]
    yaw = (xp.arctan2(y, x) - RUMBO + np.pi) % (2 * np.pi) - np.pi
    u = xp.sqrt(x ** 2 + y ** 2) + C.AFUERA * h - COXA       # el pie se abre mientras sube
    z = PIE0[:, 2] + C.ALZA * h
    d = xp.minimum(xp.sqrt(u ** 2 + z ** 2), FEMUR + TIBIA - 1e-4)
    k = xp.arccos(xp.clip((FEMUR ** 2 + TIBIA ** 2 - d ** 2) / (2 * FEMUR * TIBIA), -1., 1.)) - np.pi
    f = xp.arctan2(z, u) + xp.arccos(xp.clip((FEMUR ** 2 + d ** 2 - TIBIA ** 2) / (2 * FEMUR * d), -1., 1.))
    return xp.clip(xp.stack([yaw, f, k - DESVIO], 1).reshape(-1), BAJO, ALTO)


def objetivo(xp, ref, accion):
    """Acción en [-1, 1] -> ángulos objetivo: se suma a la marcha de referencia."""
    return xp.clip(ref + C.ESCALA * xp.clip(accion, -1., 1.), BAJO, ALTO)


def observar(xp, gyro, grav, orden, q, dq, accion, fase, amp):
    """Solo lo que mide el robot real. grav: gravedad unitaria en ejes del torso (nivelado = 0, 0, -1)."""
    return xp.concatenate([gyro * .5, grav, orden * np.array([10., 10., 3.]), q - BASE, dq * .1, accion,
                           xp.stack([xp.sin(2 * np.pi * fase), xp.cos(2 * np.pi * fase), amp])])


class PoliticaNumpy:
    """Política entrenada, sin JAX: sirve en la Raspberry Pi. Usa el .npz que guarda train.py."""
    def __init__(self, npz=None):
        self.p = None if npz is None else dict(np.load(npz)); self.reiniciar()

    def reiniciar(self):
        self.fase, self.amp, self.a, self.h = 0., 0., np.zeros(18), None

    def red(self, x):
        p = self.p; x = np.clip((x - p["media"]) / p["desv"], -1e6, 1e6); n = int(p["capas"])
        for i in range(n):
            x = x @ p[f"w{i}"] + p[f"b{i}"]
            if i < n - 1: x = x / (1 + np.exp(-x))
        return np.clip(x, -1., 1.)

    def paso(self, gyro, grav, orden, q, dq):
        """Llamar a 50 Hz. Devuelve los 18 ángulos objetivo (rad)."""
        orden = np.asarray(orden, float)
        o = observar(np, gyro, grav, orden, q, dq, self.a, self.fase, self.amp)
        self.h = np.tile(o, (C.HIST, 1)) if self.h is None else np.vstack([o, self.h[:-1]])
        self.a = np.zeros(18) if self.p is None else self.red(self.h.reshape(-1))
        self.fase, self.amp = avanzar_fase(np, self.fase, self.amp, orden)
        return objetivo(np, referencia(np, self.fase, self.amp, orden), self.a)
