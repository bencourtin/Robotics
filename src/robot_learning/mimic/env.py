"""Entorno de motion imitation (estilo DeepMimic) sobre Humanoid-v5.

El agente debe reproducir un movimiento de referencia (mocap retargeteado).
Ingredientes clave de DeepMimic (con una adaptación importante, ver abajo):
  * Reference State Initialization (RSI): cada episodio empieza en un frame
    aleatorio de la referencia, con su pose y velocidad. Así el agente ve todas
    las fases del movimiento desde el principio (y no solo el inicio).
  * Recompensa de seguimiento: pose + velocidad + efectores finales + raíz.
    Los efectores (pies/manos) se miden RELATIVOS A LA PELVIS: si el robot va
    unos centímetros atrás de la referencia, sigue recibiendo señal por caminar
    bien. Con posiciones globales, al retrasarse ~15 cm la recompensa se
    desvanece (exp(-40 e^2) ~ 0) y no hay gradiente para recuperarse.
    La raíz se premia por altura/posición (suave) y por velocidad de avance.
  * Early termination: caída (pelvis baja) o desvío global enorme.
  * Fase en la observación: el agente sabe en qué punto del movimiento está.

Acciones (en [-1, 1]), dos modos:
  "pd"     (por defecto) la acción es un OFFSET sobre el ángulo de referencia del
           siguiente frame; un controlador PD lo convierte en torque. Con
           offset 0 el robot ya intenta imitar: la red solo aprende correcciones.
  "torque" la acción es el torque directo (más difícil de entrenar).
"""

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco.humanoid_v5 import HumanoidEnv

from .motion import Motion

EE_NAMES = [("body", "right_foot"), ("body", "left_foot"),
            ("geom", "right_hand"), ("geom", "left_hand")]


class MimicHumanoidEnv(HumanoidEnv):
    def __init__(self, motion_path: str, mode: str = "pd", action_scale: float = 0.5,
                 kp_scale: float = 3.0, kd_ratio: float = 0.1, rsi: bool = True,
                 max_dev: float = 1.5, min_height: float = 0.4, **kwargs):
        # Observación base reducida: qpos (sin x,y) + qvel (45 números).
        super().__init__(
            include_cinert_in_observation=False, include_cvel_in_observation=False,
            include_qfrc_actuator_in_observation=False, include_cfrc_ext_in_observation=False,
            **kwargs,
        )
        self.mode, self.action_scale, self.rsi, self.max_dev = mode, action_scale, rsi, max_dev
        self.min_height = min_height
        m = self.model

        # Los actuadores NO están en el mismo orden que las articulaciones
        # (p. ej. abdomen_y antes que abdomen_z): mapeamos por la articulación que mueven.
        jid = m.actuator_trnid[:, 0]
        self.act_q, self.act_v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.gear = m.actuator_gear[:, 0]
        self.ctrl_max = float(m.actuator_ctrlrange[0, 1])
        self.kp = kp_scale * self.gear
        self.kd = kd_ratio * self.kp

        # Tablas de referencia precomputadas a la frecuencia del entorno.
        ref = Motion.load(motion_path).resample(self.dt)
        self.ref_q = ref.qpos
        self.ref_v = ref.velocities(m)
        self.n_frames = len(ref.qpos)
        self.ref_pelvis, self.ref_ee = self._fk_tables()
        self.ref_ee_rel = self.ref_ee - self.ref_pelvis[:, None, :]   # efectores relativos a la pelvis

        self.action_space = spaces.Box(-1.0, 1.0, (m.nu,), np.float32)
        n_obs = len(self._base_obs()) + 2 + m.nu + 3 + 3
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float64)
        self.idx = 0

    # ---- referencia ---------------------------------------------------------
    def _points(self, d: mujoco.MjData):
        pelvis = d.xpos[self.model.body("pelvis").id].copy()
        ee = np.array([d.xpos[self.model.body(n).id] if k == "body" else d.geom_xpos[self.model.geom(n).id]
                       for k, n in EE_NAMES])
        return pelvis, ee

    def _fk_tables(self):
        d = mujoco.MjData(self.model)
        pel, ee = [], []
        for q in self.ref_q:
            d.qpos[:] = q
            mujoco.mj_kinematics(self.model, d)
            p, e = self._points(d)
            pel.append(p)
            ee.append(e)
        return np.array(pel), np.array(ee)

    # ---- observación --------------------------------------------------------
    def _base_obs(self) -> np.ndarray:
        return super()._get_obs()

    def _get_obs(self) -> np.ndarray:
        d, nxt = self.data, min(self.idx + 1, self.n_frames - 1)
        phase = 2 * np.pi * self.idx / (self.n_frames - 1)
        pelvis, _ = self._points(d)
        return np.concatenate([
            self._base_obs(),
            [np.sin(phase), np.cos(phase)],                        # en qué punto del movimiento estamos
            self.ref_q[nxt][self.act_q] - d.qpos[self.act_q],      # cuánto falta para la pose objetivo
            self.ref_pelvis[nxt] - pelvis,                         # y para la posición objetivo de la pelvis
            self.ref_v[nxt][:3],                                   # velocidad de avance objetivo (mundo)
        ])

    # ---- dinámica -----------------------------------------------------------
    def reset_model(self):
        hi = self.n_frames - 2
        self.idx = int(self.np_random.integers(0, hi)) if self.rsi and self.np_random.random() > 0.2 else 0
        qpos, qvel = self.ref_q[self.idx].copy(), self.ref_v[self.idx].copy()
        qvel += self.np_random.normal(0, 0.01, qvel.shape)
        self.set_state(qpos, qvel)
        return self._get_obs()

    def _ctrl(self, a: np.ndarray, target_q: np.ndarray) -> np.ndarray:
        if self.mode == "torque":
            return a * self.ctrl_max
        target = target_q[self.act_q] + self.action_scale * a
        tau = self.kp * (target - self.data.qpos[self.act_q]) - self.kd * self.data.qvel[self.act_v]
        return np.clip(tau / self.gear, -self.ctrl_max, self.ctrl_max)

    def step(self, action):
        a = np.clip(action, -1, 1).astype(np.float64)
        target_q = self.ref_q[min(self.idx + 1, self.n_frames - 1)]
        for _ in range(self.frame_skip):   # el PD se recalcula en cada subpaso de física
            self.do_simulation(self._ctrl(a, target_q), 1)
        self.idx += 1

        d, i = self.data, self.idx
        pelvis, ee = self._points(d)
        pose_err = np.sum((self.ref_q[i][self.act_q] - d.qpos[self.act_q]) ** 2)
        dot = abs(np.dot(self.ref_q[i][3:7], d.qpos[3:7]))
        root_ang = 2 * np.arccos(np.clip(dot, 0, 1))                  # error angular de la raíz (rad)
        vel_err = np.sum((self.ref_v[i][self.act_v] - d.qvel[self.act_v]) ** 2)
        ee_err = np.sum(((ee - pelvis) - self.ref_ee_rel[i]) ** 2)       # relativo a la pelvis
        pel_err = np.sum((self.ref_pelvis[i] - pelvis) ** 2)
        rvel_err = np.sum((self.ref_v[i][:3] - d.qvel[:3]) ** 2)         # velocidad lineal de la raíz

        r_pose = np.exp(-2.0 * (pose_err + root_ang ** 2))
        r_vel = np.exp(-0.05 * vel_err)
        r_ee = np.exp(-40.0 * ee_err)
        r_pel = np.exp(-2.0 * pel_err)       # suave: a 0.6 m de error aún vale ~0.5
        r_rvel = np.exp(-2.0 * rvel_err)
        reward = 0.45 * r_pose + 0.1 * r_vel + 0.25 * r_ee + 0.1 * r_pel + 0.1 * r_rvel

        # Early termination: caída (pelvis muy baja) o desvío global enorme.
        terminated = bool(pelvis[2] < self.min_height or np.sqrt(pel_err) > self.max_dev)
        truncated = bool(i >= self.n_frames - 1)               # fin del clip
        info = {"r_pose": r_pose, "r_vel": r_vel, "r_ee": r_ee, "r_pel": r_pel, "r_rvel": r_rvel}
        return self._get_obs(), float(reward), terminated, truncated, info


def make_env(motion_path: str, **kwargs):
    return MimicHumanoidEnv(motion_path, **kwargs)
