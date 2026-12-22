"""Modelo de servo: PD interno + curva torque-velocidad de un motor DC limitado por voltaje.

Un servo robótico real tiene dentro un motor DC, una reductora y un controlador que cierra
un lazo de posición a alta frecuencia. Aquí lo imitamos a la frecuencia de la física (500 Hz):

    tau_pd  = kp·(q* - q) + kd·(q̇* - q̇) + tau_ff   (PD + feedforward opcional)
    q̇* = velocidad objetivo (opcional). Sin ella, el término derivativo frena TODA velocidad,
    también la deseada, y el servo se retrasa al seguir una trayectoria en movimiento.
    límite: el voltaje de la batería es finito, y la fuerza contraelectromotriz crece con la
    velocidad. Para un motor DC eso da una envolvente LINEAL:
        tau_max(ω) =  tau_stall · (1 - ω/ω0)       (empujando a favor del giro)
        tau_min(ω) = -tau_stall · (1 + ω/ω0)       (frenando)
    donde tau_stall = torque de bloqueo y ω0 = velocidad en vacío. Consecuencias realistas:
    a máxima velocidad ya no hay torque para acelerar más, y frenar es "más fácil".

La inercia del rotor y las fricciones van en el MJCF (armature, frictionloss, damping).
Valores TÍPICOS (sin hardware real todavía).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import actuator_names, stand_ctrl, stand_height


@dataclass(frozen=True)
class ServoSpec:
    kp: float          # N·m/rad (rigidez del lazo de posición)
    kd: float          # N·m·s/rad
    tau_stall: float   # N·m, torque de bloqueo
    omega0: float      # rad/s, velocidad en vacío


SERVO_BIG = ServoSpec(kp=60.0, kd=2.0, tau_stall=10.0, omega0=6.0)    # caderas, rodillas, hombros
SERVO_SMALL = ServoSpec(kp=30.0, kd=1.0, tau_stall=4.0, omega0=7.0)   # codo, muñeca
SERVO_GRIP = ServoSpec(kp=20.0, kd=0.5, tau_stall=2.0, omega0=8.0)    # pinza (sobre el tendón)


def spec_for(name: str) -> ServoSpec:
    if name.endswith("claw"):
        return SERVO_GRIP
    if name.endswith(("elbow", "wrist")):
        return SERVO_SMALL
    return SERVO_BIG


class Servos:
    """Banco de servos de todo el robot, vectorizado con numpy (orden = actuator_names())."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.names = actuator_names()
        assert [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)] == self.names
        specs = [spec_for(n) for n in self.names]
        self.kp = np.array([s.kp for s in specs])
        self.kd = np.array([s.kd for s in specs])
        self.tau_stall = np.array([s.tau_stall for s in specs])
        self.omega0 = np.array([s.omega0 for s in specs])
        # Índices para leer posición y velocidad de cada actuador (articulación o tendón).
        self.is_tendon = model.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON
        ids = model.actuator_trnid[:, 0]
        self.j_idx = np.where(~self.is_tendon)[0]
        self.t_idx = np.where(self.is_tendon)[0]
        self.qadr = model.jnt_qposadr[ids[self.j_idx]]
        self.vadr = model.jnt_dofadr[ids[self.j_idx]]
        self.tid = ids[self.t_idx]
        self.dof = np.full(model.nu, -1)
        self.dof[self.j_idx] = self.vadr

    def state(self, d: mujoco.MjData):
        q = np.empty(self.m.nu)
        qd = np.empty(self.m.nu)
        q[self.j_idx] = d.qpos[self.qadr]
        qd[self.j_idx] = d.qvel[self.vadr]
        # Longitud/velocidad del tendón: MuJoCo las calcula en el paso anterior (desfase de 2 ms).
        q[self.t_idx] = d.ten_length[self.tid]
        qd[self.t_idx] = d.ten_velocity[self.tid]
        return q, qd

    def torque(self, d: mujoco.MjData, q_target: np.ndarray, tau_ff: np.ndarray | None = None,
               qd_target: np.ndarray | None = None) -> np.ndarray:
        q, qd = self.state(d)
        tau = self.kp * (q_target - q) - self.kd * (qd if qd_target is None else qd - qd_target)
        if tau_ff is not None:
            tau = tau + tau_ff
        hi = self.tau_stall * (1.0 - qd / self.omega0)
        lo = -self.tau_stall * (1.0 + qd / self.omega0)
        return np.clip(tau, np.minimum(lo, hi), np.maximum(lo, hi))

    def apply(self, d: mujoco.MjData, q_target, tau_ff=None, qd_target=None) -> None:
        d.ctrl[:] = self.torque(d, q_target, tau_ff, qd_target)

    def step(self, d: mujoco.MjData, q_target, nstep: int = 1, tau_ff=None, qd_target=None) -> None:
        """Avanza nstep pasos de física recalculando el PD en cada uno (servo a 500 Hz)."""
        for _ in range(nstep):
            self.apply(d, q_target, tau_ff, qd_target)
            mujoco.mj_step(self.m, d)

    def gravity_ff(self, d: mujoco.MjData, mask: np.ndarray | None = None) -> np.ndarray:
        """Feedforward de compensación de gravedad: tau = qfrc_bias (gravedad + Coriolis).

        En reposo qfrc_bias es casi solo gravedad: si el servo la aporta directamente, el PD ya
        no necesita error para sostener el peso -> error estacionario ~0. Solo articulaciones.
        """
        ff = np.zeros(self.m.nu)
        sel = self.j_idx if mask is None else self.j_idx[mask[self.j_idx]]
        ff[sel] = d.qfrc_bias[self.dof[sel]]
        return ff


def place_standing(m: mujoco.MjModel, d: mujoco.MjData, z_extra: float = 0.0,
                   xy=(0.0, 0.0), ground: float = 0.0) -> None:
    """Resetea y coloca el robot YA en la postura de pie, con los pies tocando el suelo.

    Importante: un hexápodo es estáticamente indeterminado (6 apoyos). Si se arranca con las
    patas en otra postura y los servos las mueven con los pies en el suelo, los pies se
    arrastran y la fricción deja "trabadas" fuerzas internas grandes (se vio: 63 % del torque
    de bloqueo solo para estar de pie, frente a ~10 % apoyándolo bien).
    xy / ground: dónde apoyarlo y la altura del suelo ahí (para terrenos con heightmap).
    """
    mujoco.mj_resetData(m, d)
    d.qpos[0:2] = xy
    d.qpos[2] = ground + stand_height() + z_extra
    for name, q in zip(actuator_names(), stand_ctrl()):
        if name.endswith("claw"):
            continue
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
    mujoco.mj_forward(m, d)
