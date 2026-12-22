"""Entorno Gymnasium de locomoción del cangrejo con comando de velocidad.

Idea (estilo legged_gym / "walk these ways"): en cada episodio se sortea un comando
(vx, vy, wz) = velocidad hacia delante, lateral y de giro, en el marco del cuerpo.
La política aprende a seguir CUALQUIER comando, así que luego se puede manejar con
un joystick. Los brazos quedan fijos en su postura; solo se controlan las 18
articulaciones de las patas.

Acción: 18 valores en [-1, 1] -> desplazamiento de ±ACTION_SCALE rad sobre la postura
de pie. El modelo de servo (servo.py) convierte ese ángulo objetivo en torque (más fácil de aprender
que torques directos, y es lo que se usa en robots reales).
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from .model import build_xml, stand_ctrl
from .servo import Servos, place_standing

ACTION_SCALE = 0.4
FRAME_SKIP = 10          # 10 pasos de física de 2 ms -> control a 50 Hz
GAIT_PERIOD = 0.6        # s; reloj de marcha que se le da a la política como sin/cos
CMD_RANGE = np.array([0.3, 0.3, 0.6])  # |vx|, |vy| en m/s, |wz| en rad/s


class CrabWalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, max_steps: int = 1000, render_mode: str | None = None,
                 fixed_cmd: np.ndarray | None = None):
        self.model = mujoco.MjModel.from_xml_string(build_xml(with_object=False))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * FRAME_SKIP
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.fixed_cmd = fixed_cmd
        self._renderer = None

        # Índices de las articulaciones/actuadores de las patas (los primeros 18 actuadores).
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.model.nu)]
        self.leg_act = np.array([i for i, n in enumerate(names) if not n.startswith("arm")])
        leg_jnt = self.model.actuator_trnid[self.leg_act, 0]
        self.leg_qadr = self.model.jnt_qposadr[leg_jnt]
        self.leg_vadr = self.model.jnt_dofadr[leg_jnt]
        self.servos = Servos(self.model)
        self.base_ctrl = stand_ctrl()   # objetivos de posición (entrada de los servos)
        self.stand_q = self.base_ctrl[self.leg_act]
        self.foot_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{s}{i}_foot")
                         for s in "LR" for i in range(3)]
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.torso_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "torso_geom")

        n = len(self.leg_act)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        obs_dim = 1 + 3 + 3 + 3 + n + n + n + 3 + 2 + 6
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

    # ---------- utilidades de estado ----------
    def _body_frame(self):
        """Gravedad, velocidad lineal y angular expresadas en el marco del torso."""
        R = self.data.xmat[1].reshape(3, 3)  # cuerpo 1 = torso (0 es el mundo)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        lin = R.T @ self.data.qvel[0:3]       # qvel lineal del freejoint está en el mundo
        ang = self.data.qvel[3:6]             # la angular del freejoint ya está en el marco local
        return grav, lin, ang

    def _foot_contacts(self) -> np.ndarray:
        c = np.zeros(6)
        for k in range(self.data.ncon):
            con = self.data.contact[k]
            for i, f in enumerate(self.foot_ids):
                if f in (con.geom1, con.geom2):
                    c[i] = 1.0
        return c

    def _torso_on_floor(self) -> bool:
        for k in range(self.data.ncon):
            con = self.data.contact[k]
            if {con.geom1, con.geom2} == {self.floor_id, self.torso_geom}:
                return True
        return False

    def _obs(self) -> np.ndarray:
        grav, lin, ang = self._body_frame()
        q = self.data.qpos[self.leg_qadr] - self.stand_q
        qd = self.data.qvel[self.leg_vadr] * 0.1
        phase = 2 * np.pi * self.t * self.dt / GAIT_PERIOD
        return np.concatenate([
            [self.data.qpos[2]], grav, lin, ang * 0.25, q, qd, self.prev_action,
            self.cmd, [np.sin(phase), np.cos(phase)], self._foot_contacts(),
        ]).astype(np.float32)

    def _sample_cmd(self) -> np.ndarray:
        if self.fixed_cmd is not None:
            return np.asarray(self.fixed_cmd, dtype=float)
        cmd = self.np_random.uniform(-1, 1, 3) * CMD_RANGE
        if self.np_random.random() < 0.1:   # 10 % de episodios: quedarse quieto
            cmd[:] = 0.0
        return cmd

    # ---------- API de Gymnasium ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        place_standing(self.model, self.data, z_extra=0.005)
        self.data.qpos[self.leg_qadr] = self.stand_q + self.np_random.uniform(-0.05, 0.05, len(self.leg_qadr))
        # Fijar también los brazos en su postura de reposo para no arrancar con un tirón.
        for i in range(self.model.nu):
            if i not in self.leg_act and self.model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
                self.data.qpos[self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]]] = self.base_ctrl[i]
        mujoco.mj_forward(self.model, self.data)
        self.t = 0
        self.prev_action = np.zeros(len(self.leg_act))
        self.cmd = self._sample_cmd()
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.target = self.base_ctrl.copy()
        self.target[self.leg_act] = self.stand_q + ACTION_SCALE * action
        # El servo recalcula su PD en cada paso de física (500 Hz); la política decide a 50 Hz.
        self.servos.step(self.data, self.target, FRAME_SKIP)
        self.t += 1

        grav, lin, ang = self._body_frame()
        # --- Recompensa ---
        # Seguimiento del comando con núcleo gaussiano: 1 si es perfecto, cae suave con el error.
        r_lin = np.exp(-np.sum((lin[:2] - self.cmd[:2]) ** 2) / 0.02)
        r_yaw = np.exp(-(ang[2] - self.cmd[2]) ** 2 / 0.05)
        # Penalizaciones de "estilo": no rebotar, no balancearse, acciones suaves, poca energía.
        p_vz = lin[2] ** 2
        p_rollpitch = np.sum(ang[:2] ** 2)
        p_tilt = np.sum(grav[:2] ** 2)
        p_rate = np.sum((action - self.prev_action) ** 2)
        p_torque = np.sum(self.data.actuator_force[self.leg_act] ** 2)
        p_height = (self.data.qpos[2] - 0.20) ** 2
        reward = (1.0 * r_lin + 0.5 * r_yaw
                  - 2.0 * p_vz - 0.05 * p_rollpitch - 2.0 * p_tilt
                  - 0.01 * p_rate - 2e-4 * p_torque - 20.0 * p_height)
        self.prev_action = action.copy()

        # --- Terminación: caído (torso bajo, muy inclinado o tocando el suelo) ---
        fallen = self.data.qpos[2] < 0.10 or grav[2] > -0.6 or self._torso_on_floor()
        if fallen:
            reward -= 5.0
        truncated = self.t >= self.max_steps
        info = {"r_lin": r_lin, "r_yaw": r_yaw, "vx": lin[0], "vy": lin[1], "wz": ang[2]}
        return self._obs(), float(reward), bool(fallen), truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._cam = mujoco.MjvCamera()
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 1.4, 135, -25
        self._cam.lookat[:] = self.data.qpos[:3]  # la cámara sigue al robot
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()


def make_env(**kwargs):
    return CrabWalkEnv(**kwargs)
