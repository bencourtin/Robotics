"""Caminante para terreno irregular: trayectoria del cuerpo + apoyos en el MUNDO.

Diferencia con classic.py (que planifica todo en el marco del torso, "a ciegas"):
  - Los pies apoyados se quedan FIJOS en el mundo, donde aterrizaron de verdad. Cada ciclo se
    convierten al marco del cuerpo deseado y la IK da los ángulos -> el cuerpo avanza solo.
  - El cuerpo tiene una pose deseada: posición integrada del comando, altura sobre los apoyos
    (no sobre un suelo plano imaginario), alabeo/cabeceo.
  - El vuelo es una trayectoria en el mundo: despega vertical, avanza por encima del perfil del
    terreno (leído del mapa percibido) y baja vertical sobre el apoyo elegido.
  - El apoyo se elige con el mapa (F4: foothold.py) y la pata que despega con el scheduler
    (osciladores de fase como en classic.py, o free gait en F5).

Supuesto: estimación de estado perfecta (pose real del torso de la simulación).

Este archivo crece por fases; cada mejora tiene su opción para la ablación:
  footholds: "nominal" (punto de Raibert, solo con la altura del mapa) | "planned" (F4)
  scheduler: "phase" (osciladores) | "free" (F5)
  slope:     estrategias de pendiente (F6)
  reflex:    reflejos (F7)
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

from . import kinematics as K
from .classic import (BETA_RATE, CMD_ACCEL, CTRL_DT, K_PHASE, KI_LEVEL, PHASE_RATE_MAX, SEARCH_MAX,
                      SEARCH_SPEED, SSM_LIFT, TOUCH_N, _overlay, hermite, load_feedforward)
from .gait import GAITS, LEGS, MAX_STRIDE, SWING_TIME, select_gait
from .model import FOOT_R, LEG_LIMITS, STAND, build_xml, stand_ctrl
from .servo import Servos, place_standing
from .stability import nesm, support_margin
from .terrain import TerrainMap, TerrainSpec, generate
from . import foothold
from . import free_gait
from . import reflex as RX

BODY_H = -K.leg_fk("L1", STAND)[2]   # altura del torso sobre el CENTRO de los pies (0.187 m)
CLEARANCE = 0.03                     # m: holgura del pie sobre el perfil del terreno en vuelo
LIFT_MIN = 0.04                      # m: altura mínima de paso
LEASH = 0.02                         # m: cuánto puede adelantarse la pose deseada a la real
ANCHOR_BAND = 0.01                   # m: el objetivo de un pie apoyado no se aleja más que esto del pie real
UNLOADED_MAX = 0.3                   # s: un pie "apoyado" sin carga más tiempo que esto vuelve a buscar suelo
PRESS = 0.01                         # m: el pie apunta un poco POR DEBAJO de la superficie para
                                     #    cargar el sensor al aterrizar (si no, "llega tarde")
STROKE_LIMIT = MAX_STRIDE / 2 + 0.03 # m: cuánto puede quedar un pie apoyado por detrás de su nominal
STROKE_SOFT = 0.03                   # m: zona en la que el cuerpo va frenando antes del límite
# Postura de TRANSPORTE de las pinzas: recogidas en alto delante del cuerpo. En la postura de
# reposo cuelgan casi hasta el suelo y chocaban con los escalones (frenaban el cuerpo).
CARRY_TCP = (0.36, 0.11, -0.01)      # punto de agarre (marco del torso), espejado en y para armR
CARRY_PHI = 1.48                     # ángulo de ataque (rad): pinza casi vertical; puntas a ~16 cm del suelo
# (el brazo no se pliega más cerca del cuerpo con los límites actuales de codo y muñeca)


# Pendientes (principio 5)
TILT_FOLLOW = 0.7      # fracción de la inclinación del terreno que sigue el cuerpo (0 = nivelado)
SLOPE_LOWER = 0.003    # m por grado por encima de SLOPE_LOWER_FROM: bajar el cuerpo
SLOPE_LOWER_FROM = 10.0
SLOPE_SLOW = ((15.0, 1.0), (35.0, 0.4))   # (grados, factor de velocidad): frenar en pendiente


def fit_plane(P):
    """Plano z = a·x + b·y + c por mínimos cuadrados (P: puntos N×3, N ≥ 3)."""
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    return np.linalg.lstsq(A, P[:, 2], rcond=None)[0]


def carry_targets():
    """Objetivos de posición con las pinzas en postura de transporte (resto = de pie)."""
    from .model import actuator_names
    q = stand_ctrl()
    names = actuator_names()
    for a, side in (("armL", 1), ("armR", -1)):
        x, y, z = CARRY_TCP
        res = K.arm_ik(a, np.array([x, side * y, z]), CARRY_PHI)
        assert res.ok, f"postura de transporte inalcanzable para {a}: {res}"
        for j, v in zip(("yaw", "pitch", "elbow", "wrist"), res.q):
            q[names.index(f"{a}_{j}")] = v
    return q


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    Rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def yaw_of(R):
    return np.arctan2(R[1, 0], R[0, 0])


class TerrainWalker:
    def __init__(self, model, tmap: TerrainMap, gait="auto", footholds="nominal", scheduler="phase",
                 slope=False, reflex=False, reflex_slip=True):
        self.m, self.map = model, tmap
        # Mapa para PLANIFICAR pisadas y vuelos: copia del percibido donde los reflejos anotan los
        # obstáculos descubiertos. El plano del cuerpo (pendientes) se sigue estimando con el
        # mapa original: si los obstáculos marcados entraban ahí, inclinaban la postura.
        import copy
        self.plan_map = copy.deepcopy(tmap)
        self.servos = Servos(model)
        self.auto = gait == "auto"
        self.gait0 = "wave" if self.auto else gait
        self.footholds, self.scheduler, self.slope, self.reflex = footholds, scheduler, slope, reflex
        self.reflex_slip = reflex_slip
        names = self.servos.names
        self.leg_ids = {n: [names.index(f"{n}_{j}") for j in ("hip", "knee1", "knee2")] for n in LEGS}
        self.lo = np.array([LEG_LIMITS[j][0] for j in ("hip", "knee1", "knee2")])
        self.hi = np.array([LEG_LIMITS[j][1] for j in ("hip", "knee1", "knee2")])
        self.foot_g = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot") for n in LEGS}

    # ------------------------------------------------------------------ estado
    def reset(self, d):
        R = d.xmat[1].reshape(3, 3)
        com = R.T @ (d.subtree_com[1] - d.xpos[1])
        shift = np.array([com[0], com[1], 0.0])
        self.p_nom = {n: K.leg_fk(n, STAND) + shift for n in LEGS}      # pie nominal, marco del torso
        self.t = 0.0
        self.cmd = np.zeros(3)
        self.pos_d = d.xpos[1].copy()
        self.yaw_d = yaw_of(R)
        self.roll_d = self.pitch_d = 0.0
        self.ir = self.ip = 0.0
        self._shift = np.zeros(3)
        self._plane = (0.0, 0.0, 0.0)
        self._plane_t = None
        if hasattr(self, "_plane_z"):
            del self._plane_z
        self.foot_w = {n: d.geom_xpos[self.foot_g[n]].copy() for n in LEGS}   # pies en el mundo
        self.state = {n: "stance" for n in LEGS}                            # stance | swing | search
        self.sw = {}                                                          # datos del vuelo por pata
        self.gait_key = self.gait0
        self.gait = GAITS[self.gait_key]
        self.beta = self.gait.beta
        self.phi = {n: float(self.gait.offsets[n]) for n in LEGS}
        self.phi_ref = 0.0
        self.base_q = carry_targets()
        self.q_target = self.base_q.copy()
        self.qd_target = np.zeros(self.m.nu)
        self.tau_ff = np.zeros(self.m.nu)
        self._q_prev = None
        self.stats = dict(ik_clips=0, lift_delays=0, touchdowns=0, forbidden_steps=0, late=0)
        self.last_lift = {}
        self.exclude = []                 # zonas a evitar descubiertas por los reflejos (x, y, r)
        self.slow_until = -1.0
        self.stats.update(reflex_elevator=0, reflex_replan=0, reflex_search=0, reflex_slip=0)
        self.unloaded = {n: 0.0 for n in LEGS}
        self.n_swing_log = []
        self.saturated = False

    def touch(self, d):
        return np.array([d.sensor(f"{n}_touch").data[0] for n in LEGS])

    def stance_legs(self):
        return [n for n in LEGS if self.state[n] == "stance"]

    # ------------------------------------------------------------------ cuerpo
    def _body_pose_cmd(self, d, cmd, dt):
        """Pose deseada del cuerpo (posición, orientación) para este ciclo."""
        R_a = d.xmat[1].reshape(3, 3)
        p_a = d.xpos[1]
        # Avance en el plano según el comando (en el marco del cuerpo, girado por la guiñada).
        c, s = np.cos(self.yaw_d), np.sin(self.yaw_d)
        self.pos_d[:2] += np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]]) * dt
        self.yaw_d += cmd[2] * dt
        # Desplazamiento cuesta arriba (pendientes), filtrado para no dar tirones.
        self._shift += np.clip(self.slope_shift() - self._shift, -0.05 * dt, 0.05 * dt)
        # Correa: la pose deseada no puede alejarse mucho de la real (si un pie resbala o el
        # cuerpo se retrasa, no acumula un error enorme que la IK no pueda cumplir). Se compara
        # con la pose real MENOS el desplazamiento: si no, el desplazamiento se volvía a sumar en
        # cada ciclo y el cuerpo se deslizaba hacia delante sin control.
        ref = p_a[:2] - self._shift[:2]
        self.pos_d[:2] = ref + np.clip(self.pos_d[:2] - ref, -LEASH, LEASH)
        self.yaw_d = yaw_of(R_a) + np.clip((self.yaw_d - yaw_of(R_a) + np.pi) % (2 * np.pi) - np.pi, -0.1, 0.1)
        # Altura: sobre el plano de los apoyos en la posición del cuerpo (no sobre un suelo plano
        # imaginario). Sin estrategia de pendiente: sobre la media de los apoyos.
        touch = self.touch(d)
        st = [n for i, n in enumerate(LEGS) if self.state[n] == "stance" and touch[i] >= TOUCH_N] or self.stance_legs() or LEGS
        if self.slope:
            # Suelo = plano ajustado al mapa bajo el cuerpo (estable, no depende de qué pies apoyan).
            z_feet = self._plane_z + FOOT_R
        else:
            z_feet = np.mean([self.foot_w[n][2] for n in st])
        z_target = z_feet + BODY_H + self._height_offset(d)
        self.pos_d[2] += np.clip(z_target - self.pos_d[2], -0.05 * dt / CTRL_DT, 0.05 * dt / CTRL_DT) * 0.2
        # Orientación deseada + corrección integral por la flexibilidad (como la nivelación de classic).
        roll_t, pitch_t = self._tilt_target(d)
        self.roll_d += np.clip(roll_t - self.roll_d, -0.5 * dt, 0.5 * dt)
        self.pitch_d += np.clip(pitch_t - self.pitch_d, -0.5 * dt, 0.5 * dt)
        roll_a = np.arctan2(R_a[2, 1], R_a[2, 2])
        pitch_a = np.arcsin(np.clip(-R_a[2, 0], -1, 1))
        self.ir = np.clip(self.ir + KI_LEVEL * (self.roll_d - roll_a) * dt, -0.2, 0.2)
        self.ip = np.clip(self.ip + KI_LEVEL * (self.pitch_d - pitch_a) * dt, -0.2, 0.2)
        return self.pos_d + self._shift, rot(self.roll_d + self.ir, self.pitch_d + self.ip, self.yaw_d)

    # ------------------------------------------------------------------ pendientes (F6)
    def _terrain_plane(self):
        """Plano del terreno bajo el robot -> (pendiente hacia delante, hacia la izquierda) en el
        marco de la guiñada del cuerpo, y el ángulo total en grados.

        Se ajusta al MAPA de alturas en una rejilla bajo la huella del cuerpo (49 puntos) y se
        filtra en el tiempo. La primera versión lo ajustaba a los 3-4 pies apoyados del momento:
        cambiaba de golpe cada vez que una pata despegaba o aterrizaba (sobre todo con pies en dos
        planos distintos, al empezar una rampa) y el cuerpo se tambaleaba hasta 30°.
        """
        if getattr(self, "_plane_t", None) == self.t:
            return self._plane
        c, s = np.cos(self.yaw_d), np.sin(self.yaw_d)
        g = np.linspace(-0.3, 0.3, 7)
        GX, GY = np.meshgrid(g + 0.03, g)
        wx = self.pos_d[0] + c * GX - s * GY
        wy = self.pos_d[1] + s * GX + c * GY
        P = np.stack([wx.ravel(), wy.ravel(), self.map.h(wx.ravel(), wy.ravel())], 1)
        a, b, c0 = fit_plane(P)
        zb = a * self.pos_d[0] + b * self.pos_d[1] + c0          # altura del plano bajo el cuerpo
        self._plane_z = zb if not hasattr(self, "_plane_z") else self._plane_z + CTRL_DT / 0.2 * (zb - self._plane_z)
        fwd, left = a * c + b * s, -a * s + b * c
        alpha = CTRL_DT / 0.4                              # filtro de 0.4 s
        f0, l0, _ = getattr(self, "_plane", (fwd, left, 0.0))
        fwd, left = f0 + alpha * (fwd - f0), l0 + alpha * (left - l0)
        self._plane = (fwd, left, float(np.degrees(np.arctan(np.hypot(fwd, left)))))
        self._plane_t = self.t
        return self._plane

    def _height_offset(self, d):
        """Bajar el cuerpo en pendientes fuertes (menos altura = el CoM se sale menos del apoyo)."""
        if not self.slope:
            return 0.0
        return -SLOPE_LOWER * max(0.0, self._terrain_plane()[2] - SLOPE_LOWER_FROM)

    def _tilt_target(self, d):
        """Postura: inclinar el cuerpo una fracción de la pendiente del terreno. Si el cuerpo
        sigue nivelado sobre un escalón o una cuesta, las patas de la parte baja no alcanzan el
        suelo y el robot vuelca hacia atrás (se vio en los escalones de 8 cm)."""
        if not self.slope:
            return 0.0, 0.0
        fwd, left, _ = self._terrain_plane()
        # rot(): cabeceo positivo = morro ABAJO; alabeo positivo = lado izquierdo ARRIBA.
        return TILT_FOLLOW * np.arctan(left), -TILT_FOLLOW * np.arctan(fwd)

    def slope_shift(self):
        """Desplazamiento del cuerpo cuesta ARRIBA para centrar la proyección del CoM:
        en un plano inclinado θ, un CoM a altura h se proyecta h·tanθ cuesta abajo."""
        if not self.slope:
            return np.zeros(3)
        fwd, left, _ = self._terrain_plane()
        c, s = np.cos(self.yaw_d), np.sin(self.yaw_d)
        g_up = np.array([fwd * c - left * s, fwd * s + left * c])   # gradiente en el mundo (cuesta arriba)
        return np.array([*(BODY_H * g_up), 0.0])

    def slope_speed(self):
        if not self.slope:
            return 1.0
        (a0, f0), (a1, f1) = SLOPE_SLOW
        return float(np.interp(self._terrain_plane()[2], [a0, a1], [f0, f1]))

    # ------------------------------------------------------------------ apoyos
    def nominal_foothold(self, n, cmd, t_rem):
        """Heurística de Raibert: dónde estará la cadera al aterrizar + medio recorrido del apoyo."""
        ts = self.beta * SWING_TIME / (1 - self.beta)
        yaw = self.yaw_d + cmd[2] * t_rem
        c, s = np.cos(self.yaw_d), np.sin(self.yaw_d)
        p_body = self.pos_d[:2] + np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]]) * t_rem
        pn = self.p_nom[n]
        v_rel = np.array([cmd[0] - cmd[2] * pn[1], cmd[1] + cmd[2] * pn[0]])   # v + ω × p (marco cuerpo)
        local = pn[:2] + v_rel * ts / 2
        cy, sy = np.cos(yaw), np.sin(yaw)
        xy = p_body + np.array([cy * local[0] - sy * local[1], sy * local[0] + cy * local[1]])
        return np.array([xy[0], xy[1], float(self.map.h(*xy)) + FOOT_R])

    def choose_foothold(self, d, n, cmd, t_rem):
        nom = self.nominal_foothold(n, cmd, t_rem)
        if self.footholds != "planned":
            return nom
        # Pose prevista del cuerpo al aterrizar.
        c, s = np.cos(self.yaw_d), np.sin(self.yaw_d)
        pb = self.pos_d.copy()
        pb[:2] += np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]]) * t_rem
        Rb = rot(self.roll_d, self.pitch_d, self.yaw_d + cmd[2] * t_rem)
        others = np.array([self.foot_w[k] for k in LEGS if k != n and self.state[k] == "stance"])
        v = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
        p, info = foothold.plan(self.plan_map, n, nom, pb, Rb, others, d.subtree_com[1],
                                exclude=getattr(self, "exclude", []),
                                travel=v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else None)
        self.stats["wide_search"] = self.stats.get("wide_search", 0) + int(info.get("wide", False))
        self.stats["no_foothold"] = self.stats.get("no_foothold", 0) + int(p is None)
        self.stats["shifted"] = self.stats.get("shifted", 0) + int(info.get("dist", 0) > 0.015)
        return p

    def _swing_apex(self, ps, pe):
        """Altura máxima del vuelo: por encima del perfil del terreno entre despegue y aterrizaje."""
        s = np.linspace(0, 1, 12)
        path = ps[None, :2] + s[:, None] * (pe[:2] - ps[:2])[None, :]
        top = float(np.max(self.plan_map.h(path[:, 0], path[:, 1])))
        return max(top + FOOT_R + CLEARANCE, max(ps[2], pe[2]) + LIFT_MIN)

    def swing_point(self, n, sigma):
        """Vuelo en 3 tiempos (mundo): subir casi vertical, avanzar alto, bajar casi vertical."""
        w = self.sw[n]
        ps, pe, apex = w["ps"], w["pe"], w["apex"]
        sh = np.clip((sigma - 0.15) / 0.7, 0, 1)                 # el avance horizontal empieza tarde
        p = hermite(ps, pe, np.zeros(3), np.zeros(3), sh)        # velocidad cero en el mundo al despegar/aterrizar
        if sigma < 0.5:
            u = np.clip(sigma / 0.3, 0, 1)
            z = ps[2] + (apex - ps[2]) * u * u * (3 - 2 * u)
        else:
            u = np.clip((sigma - 0.65) / 0.35, 0, 1)
            z = apex + (pe[2] - apex) * u * u * (3 - 2 * u)
        p[2] = z
        return p

    # ------------------------------------------------------------------ scheduler
    def _schedule_phase(self, d, cmd, T):
        """Osciladores de fase (como classic.py) con permiso de despegue en 3D."""
        self.phi_ref += CTRL_DT / T
        for n in LEGS:
            e = (self.gait.offsets[n] - (self.phi[n] - self.phi_ref) + 0.5) % 1.0 - 0.5
            self.phi[n] += CTRL_DT / T * (1.0 + np.clip(K_PHASE * e, -PHASE_RATE_MAX, PHASE_RATE_MAX))
        lift = []
        for n in LEGS:
            frac = self.phi[n] % 1.0
            if frac < 1.0 - self.beta and self.state[n] == "stance":
                if self.can_lift(d, n, cmd):
                    lift.append(n)
                else:
                    self.phi[n] = np.floor(self.phi[n]) - 1e-6
                    self.stats["lift_delays"] += 1
        return lift

    def _start_swing(self, n, pe):
        ps = self.foot_w[n].copy()
        pe = pe.copy()
        pe[2] -= PRESS
        self.sw[n] = dict(ps=ps, pe=pe, apex=self._swing_apex(ps, pe + [0, 0, PRESS]), t0=self.t)
        self.state[n] = "swing"
        self.last_lift[n] = self.t

    def _schedule_free(self, d, cmd):
        """Free gait: levantar las patas más prioritarias que cumplan las restricciones."""
        swinging = {n for n in LEGS if self.state[n] != "stance"}
        # Máximo de patas en el aire según la marcha elegida (que ya se limita por la pendiente en
        # control()). Un límite extra aquí dejaba al free gait sin capacidad en pendiente: a 0.1 m/s
        # hacen falta ~2 patas en el aire de media y el free gait no las encaja tan bien como un
        # patrón fijo. La seguridad la da el permiso de despegue (can_lift), pata a pata.
        max_sw = free_gait.MAX_SWING[self.gait_key]
        for prio, n, urg in free_gait.priorities(self, cmd, STROKE_LIMIT):
            if len(swinging) >= max_sw:
                break
            if urg < free_gait.URGENCY_MIN:
                continue
            if free_gait.NEIGHBORS[n] & swinging:
                continue
            if not self.can_lift(d, n, cmd, extra_out=swinging):
                self.stats["lift_delays"] += 1
                continue
            pe = self.choose_foothold(d, n, cmd, SWING_TIME)
            if pe is None:
                continue
            self._start_swing(n, pe)
            swinging.add(n)

    def can_lift(self, d, n, cmd, extra_out=()):
        """Permiso de despegue: el resto de apoyos debe sostener el CoM (ahora y al final del vuelo)."""
        sup = [self.foot_w[k] for k in LEGS if k != n and k not in extra_out and self.state[k] == "stance"]
        if len(sup) < 3:
            return False
        com = d.subtree_com[1]
        v = np.array([np.cos(self.yaw_d) * cmd[0] - np.sin(self.yaw_d) * cmd[1],
                      np.sin(self.yaw_d) * cmd[0] + np.cos(self.yaw_d) * cmd[1], 0.0])
        return min(support_margin(com, sup), support_margin(com + v * SWING_TIME, sup)) >= SSM_LIFT

    # ------------------------------------------------------------------ control
    def control(self, d, cmd_target):
        dt = CTRL_DT
        self.t += dt
        self.cmd += np.clip(np.asarray(cmd_target, float) - self.cmd, -CMD_ACCEL * dt, CMD_ACCEL * dt)
        cmd = self.cmd.copy()
        foot_speed = lambda c: max(np.hypot(c[0] - c[2] * p[1], c[1] + c[2] * p[0]) for p in self.p_nom.values())
        if self.auto:
            new = select_gait(self.gait_key, foot_speed(np.asarray(cmd_target, float)))
            if self.slope:   # en pendiente fuerte, limitar la marcha (más apoyos = más margen)
                ang = self._terrain_plane()[2]
                cap = "tripod" if ang < 12 else ("tetrapod" if ang < 22 else "wave")
                order = ["wave", "tetrapod", "tripod"]
                new = order[min(order.index(new), order.index(cap))]
            if new != self.gait_key:
                self.gait_key, self.gait = new, GAITS[new]
        self.beta += np.clip(self.gait.beta - self.beta, -BETA_RATE * dt, BETA_RATE * dt)
        T = SWING_TIME / (1.0 - self.beta)
        ts = self.beta * T
        need = foot_speed(cmd) * ts
        self.saturated = need > MAX_STRIDE
        if self.saturated:
            cmd *= MAX_STRIDE / need
        # Gobernador de velocidad (estabilidad durante el movimiento): si un pie apoyado se está
        # quedando sin recorrido (su despegue está retenido o llega tarde), el cuerpo FRENA. Sin
        # esto, el cuerpo seguía avanzando y las caderas se salían de su rango.
        # Para PLANIFICAR (apoyos, prioridades) se usa la velocidad pedida, no la que deja pasar el
        # gobernador: con el cuerpo frenado el comando era 0, el apoyo nominal no avanzaba y la
        # pata daba pasos en el sitio para siempre (bloqueo frente a una zanja).
        cmd_plan = cmd.copy()
        self.speed_factor = self._stroke_governor(cmd) * self.slope_speed() * (0.5 if self.t < self.slow_until else 1.0)
        cmd *= self.speed_factor
        touch = self.touch(d)

        # 1) Scheduler: qué patas despegan ahora.
        if self.scheduler == "free":
            self._schedule_free(d, cmd_plan)
        else:
            for n in self._schedule_phase(d, cmd, T):
                pe = self.choose_foothold(d, n, cmd_plan, SWING_TIME)
                if pe is None:          # ningún apoyo válido: no despegar (el gobernador frenará el cuerpo)
                    self.phi[n] = np.floor(self.phi[n]) - 1e-6
                    continue
                self._start_swing(n, pe)
        self.n_swing_log.append(sum(self.state[n] != "stance" for n in LEGS))

        # 2) Vuelos y aterrizajes.
        for i, n in enumerate(LEGS):
            if self.state[n] == "swing":
                w = self.sw[n]
                sigma = (self.t - w["t0"]) / SWING_TIME
                shin = d.sensor(f"{n}_shin").data[0]
                refractory = self.t - w.get("reflex_t", -1.0) < RX.REFRACTORY
                if self.reflex and not refractory and RX.collision_in_swing(
                        sigma, touch[i], shin, TOUCH_N, d.geom_xpos[self.foot_g[n]][2], w["ps"][2]):
                    self._elevator_reflex(d, n, cmd_plan)
                elif sigma > 0.6 and touch[i] > TOUCH_N:
                    self._touchdown(d, n)
                elif sigma >= 1.0:
                    self.state[n] = "search"      # el suelo no estaba donde decía el mapa
                    self.stats["late"] += 1
                    w["z"] = w["pe"][2]           # (w conserva "ps": el reflejo de búsqueda puede volver ahí)
                else:
                    self.foot_w[n] = self.swing_point(n, sigma)
            elif self.state[n] == "search":
                w = self.sw[n]
                if touch[i] > TOUCH_N:
                    self._touchdown(d, n)
                elif w["z"] < w["pe"][2] - SEARCH_MAX:
                    if self.reflex and "ps" in w and not w.get("back"):
                        # Reflejo de búsqueda: no hay suelo -> volver al punto de despegue.
                        self.stats["reflex_search"] += 1
                        self.exclude.append((w["pe"][0], w["pe"][1], RX.EXCLUDE_R))
                        real = d.geom_xpos[self.foot_g[n]].copy()
                        back = w["ps"].copy()
                        self.sw[n] = dict(ps=real, pe=back - [0, 0, PRESS], apex=max(real[2], back[2]) + LIFT_MIN,
                                          t0=self.t, back=True)
                        self.state[n] = "swing"
                    else:
                        self._touchdown(d, n)
                else:
                    w["z"] -= SEARCH_SPEED * dt
                    self.foot_w[n] = np.array([w["pe"][0], w["pe"][1], w["z"]])
            else:
                real = d.geom_xpos[self.foot_g[n]]
                if self.reflex and self.reflex_slip and np.linalg.norm(real[:2] - self.foot_w[n][:2]) > RX.SLIP_DIST:
                    self.stats["reflex_slip"] += 1      # tropiezo: re-anclar y frenar un momento
                    self.slow_until = self.t + RX.SLOW_TIME
                    self.foot_w[n][:2] = real[:2]
                if touch[i] >= TOUCH_N:
                    # Pie APOYADO con carga: objetivo fijo en el mundo, ANCLADO al pie real con una
                    # banda muerta. Si el objetivo quedaba fijo para siempre, cualquier deslizamiento
                    # hacía que la pata "peleara" con el suelo (más deslizamiento, el robot resbalaba
                    # cuesta abajo); si se copiaba el pie real en cada ciclo, la pata perdía rigidez.
                    self.unloaded[n] = 0.0
                    self.foot_w[n] = real + np.clip(self.foot_w[n] - real, -ANCHOR_BAND, ANCHOR_BAND)
                else:
                    # Sin carga: NO seguir al pie real (si la pata no alcanza, el pie sube y el
                    # objetivo lo seguía hacia arriba: bucle que llevó el cuerpo a 0.56 m). Bajar
                    # despacio hacia el suelo del mapa y, si dura, volver a buscar apoyo.
                    self.unloaded[n] += dt
                    ground = float(self.map.h(*self.foot_w[n][:2])) + FOOT_R
                    self.foot_w[n][2] = max(min(self.foot_w[n][2], real[2]) - 0.3 * SEARCH_SPEED * dt,
                                            ground - SEARCH_MAX)
                    if self.unloaded[n] > UNLOADED_MAX:
                        self.state[n] = "search"
                        self.sw[n] = dict(pe=np.array([real[0], real[1], ground - PRESS]), z=min(real[2], ground + 0.02))
                        self.unloaded[n] = 0.0

        # 3) Cuerpo y articulaciones.
        p_cmd, R_cmd = self._body_pose_cmd(d, cmd, dt)
        q = self.base_q.copy()
        for n in LEGS:
            pb = R_cmd.T @ (self.foot_w[n] - p_cmd)
            res = K.leg_ik(n, pb)
            if not res.ok:
                self.stats["ik_clips"] += 1
            q[self.leg_ids[n]] = np.clip(res.q, self.lo, self.hi)
        self.qd_target = (q - self._q_prev) / dt if self._q_prev is not None else np.zeros_like(q)
        self._q_prev = q
        self.q_target = q
        # 4) Feedforward de carga con la normal del mapa en cada pie.
        R_a = d.xmat[1].reshape(3, 3)
        self.tau_ff = load_feedforward(self.servos, d, self.leg_ids,
                                       {n: R_a.T @ (touch[i] * self.map.normal(*self.foot_w[n][:2]))
                                        for i, n in enumerate(LEGS)})
        return q

    def behind(self, n, cmd):
        """Cuánto está el pie apoyado por DETRÁS de su posición nominal, medido en la dirección
        en que se mueve respecto al cuerpo (marco del cuerpo deseado). Grande = poco recorrido."""
        R = rot(0, 0, self.yaw_d)
        pb = R.T @ (self.foot_w[n] - self.pos_d - self._shift)
        pn = self.p_nom[n]
        v = np.array([cmd[0] - cmd[2] * pn[1], cmd[1] + cmd[2] * pn[0]])
        sp = np.linalg.norm(v)
        if sp < 1e-6:
            return float(np.linalg.norm(pb[:2] - pn[:2]))
        return float(-(pb[:2] - pn[:2]) @ (v / sp))

    def joint_margin(self, n):
        """Holgura articular (rad) del pie apoyado con la pose deseada actual (negativa = fuera de rango)."""
        pb = rot(self.roll_d + self.ir, self.pitch_d + self.ip, self.yaw_d).T @ (
            self.foot_w[n] - self.pos_d - getattr(self, "_shift", np.zeros(3)))
        res = K.leg_ik(n, pb)
        return float(np.min(np.minimum(res.q - self.lo, self.hi - res.q))) if res.reachable else -1.0

    def _stroke_governor(self, cmd):
        worst = max((self.behind(n, cmd) for n in self.stance_legs()), default=0.0)
        return float(np.clip((STROKE_LIMIT - worst) / STROKE_SOFT, 0.0, 1.0))

    def _elevator_reflex(self, d, n, cmd):
        """Choque en vuelo: retraer y subir; tras varios intentos, marcar el obstáculo y cambiar de apoyo."""
        w = self.sw[n]
        real = d.geom_xpos[self.foot_g[n]].copy()
        attempts = w.get("attempts", 0) + 1
        self.stats["reflex_elevator"] += 1
        # El obstáculo está DELANTE del pie (en la dirección del vuelo) y su borde superior por
        # encima del pie (si no, no lo habría tocado): se anota en el mapa de planificación.
        pe = w["pe"]
        dv = pe[:2] - w["ps"][:2]
        dv = dv / np.linalg.norm(dv) if np.linalg.norm(dv) > 1e-6 else np.zeros(2)
        ox, oy = real[:2] + dv * 0.04
        RX.mark_obstacle(self.plan_map, ox, oy, real[2] - FOOT_R + 0.03)
        if attempts > RX.MAX_ATTEMPTS:
            self.stats["reflex_replan"] += 1
            self.exclude.append((ox, oy, RX.EXCLUDE_R))
            new = self.choose_foothold(d, n, cmd, SWING_TIME)
            if new is not None:
                pe = new.copy()
                pe[2] -= PRESS
            attempts = 0
        ps = RX.retract_point(real, w["ps"], pe)
        apex = max(self._swing_apex(ps, pe + [0, 0, PRESS]), w["apex"] + RX.RAISE)
        self.sw[n] = dict(ps=ps, pe=pe, apex=apex, t0=self.t, attempts=attempts, reflex_t=self.t)

    def _touchdown(self, d, n):
        """Aterrizaje: el pie queda fijo en el mundo donde está DE VERDAD (no donde se pidió)."""
        self.foot_w[n] = d.geom_xpos[self.foot_g[n]].copy()
        self.state[n] = "stance"
        self.stats["touchdowns"] += 1
        self.last_touchdown = (n, self.foot_w[n].copy())


# ===================================================================== suavidad
def smoothness_summary(L, impacts, skip_s=2.0):
    """Métricas de suavidad de un recorrido (se descartan los primeros segundos de arranque).

      act_rate  RMS de la velocidad de los objetivos articulares (rad/s): cambios bruscos de mando.
      jerk      RMS y p95 de la derivada de la aceleración del torso (m/s³): sacudidas que se
                sentirían en el cuerpo (y en la cámara/lidar).
      ang_rate  RMS de la velocidad de alabeo+cabeceo (°/s): balanceo del cuerpo.
      vz        RMS de la velocidad vertical del torso (cm/s): rebote.
      impact    pico medio de fuerza al aterrizar / carga estática por pie (1 = sin golpe).
      slip      velocidad media de los pies apoyados sobre el suelo (cm/s).
    """
    n0 = int(skip_s / CTRL_DT)
    g = lambda k: np.asarray(L[k][n0:]) if len(L[k]) > n0 else np.asarray(L[k])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if len(a) else np.nan
    j = g("jerk")
    return dict(act_rate=rms(g("act_rate")), jerk_rms=rms(j),
                jerk_p95=float(np.percentile(j, 95)) if len(j) else np.nan,
                ang_rate=np.degrees(rms(g("ang_rate"))), vz=100 * rms(g("vz")),
                impact=float(np.mean(impacts)) if impacts else np.nan,
                slip=100 * float(np.mean(g("slip"))) if len(g("slip")) else np.nan)


# ===================================================================== simulación de un circuito
GOALS = {"flat": 4.0, "rough": 6.0, "slope": 4.6, "slope_side": 4.0, "steps": 5.7, "obstacles": 4.8, "mixed": 8.8}


def run_course(spec: TerrainSpec, controller="terrain", speed=0.10, time_factor=2.5, video=None,
               quiet=True, **walker_kw):
    """Recorre el circuito del terreno hasta x = meta. Un 'piloto' simple mantiene el rumbo
    (corrige y y la guiñada) para no salirse del terreno. Devuelve métricas."""
    if video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    world = generate(spec)
    xml = build_xml(False, hfield=world.hfield)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    if controller == "classic":
        from .classic import ClassicWalker
        w = ClassicWalker(m, walker_kw.get("gait", "auto"))
    else:
        w = TerrainWalker(m, world.perceived_map, **walker_kw)
    place_standing(m, d)
    w.servos.step(d, stand_ctrl(), 250)
    w.reset(d)
    goal = GOALS[spec.kind]
    steps = int(goal / speed * time_factor / CTRL_DT)
    nsub = int(round(CTRL_DT / m.opt.timestep))
    mass = m.body_mass[1:].sum()
    foot_g = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot") for n in LEGS]
    tm = world.true_map
    log = {k: [] for k in ("t", "x", "ssm", "nesm", "power", "tilt", "shin",
                           "act_rate", "jerk", "ang_rate", "vz", "slip")}
    # Métricas de SUAVIDAD (ver smoothness_summary): estado previo para derivadas e impactos.
    prev_q = prev_acc = prev_feet = None
    impacts, pending = [], {}          # pico de fuerza tras cada aterrizaje / aterrizajes en curso
    W_FOOT = mass * 9.81 / 6           # carga estática por pie (para normalizar los impactos)
    fell = reached = False
    frames, renderer, forbidden, prev_state = [], None, 0, {}
    prev_on = {}
    for k in range(steps):
        R = d.xmat[1].reshape(3, 3)
        y, yaw = d.qpos[1], yaw_of(R)
        cmd = (speed, np.clip(-0.5 * y, -0.05, 0.05), np.clip(-1.0 * yaw - 0.5 * y, -0.3, 0.3))
        q = w.control(d, cmd)
        w.servos.step(d, q, nsub, tau_ff=w.tau_ff, qd_target=w.qd_target)
        R = d.xmat[1].reshape(3, 3)
        if d.qpos[2] < tm.h(d.qpos[0], d.qpos[1]) + 0.08 or R[2, 2] < 0.6:
            fell = True
            break
        feet = np.array([d.geom_xpos[g] for g in foot_g])
        touch = np.array([d.sensor(f"{n}_touch").data[0] for n in LEGS])
        on = touch > TOUCH_N
        # Pisadas en zonas prohibidas (zanjas): pie con carga sobre una celda prohibida.
        for i, n in enumerate(LEGS):
            if on[i] and not prev_state.get(n, False) and tm.is_forbidden(feet[i, 0], feet[i, 1]):
                forbidden += 1
            prev_state[n] = on[i]
        com = d.subtree_com[1]
        log["t"].append(k * CTRL_DT); log["x"].append(d.qpos[0])
        log["ssm"].append(support_margin(com, feet[on]) if on.sum() >= 3 else -np.inf)
        log["nesm"].append(nesm(com, feet[on]) if on.sum() >= 3 else -np.inf)
        log["power"].append(np.sum(np.abs(d.actuator_force[:18] * d.qvel[w.servos.vadr[:18]])))
        log["tilt"].append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        log["shin"].append(sum(d.sensor(f"{n}_shin").data[0] > 1.0 for n in LEGS))
        # --- Suavidad ---
        qt = np.asarray(w.q_target)[:18]
        acc = d.sensor("imu_acc").data.copy()
        if prev_q is not None:
            log["act_rate"].append(np.sqrt(np.mean(((qt - prev_q) / CTRL_DT) ** 2)))      # rad/s
            log["jerk"].append(np.linalg.norm(acc - prev_acc) / CTRL_DT)                   # m/s³
            log["slip"].append(np.mean(np.linalg.norm((feet - prev_feet)[on, :2], axis=1)) / CTRL_DT
                               if on.any() else 0.0)                                       # m/s
        log["ang_rate"].append(np.linalg.norm(d.sensor("imu_gyro").data[:2]))              # alabeo+cabeceo
        log["vz"].append(d.sensor("imu_vel").data[2])
        for i, n in enumerate(LEGS):                                                      # impactos
            if on[i] and not prev_on.get(n, True) and n not in pending:
                pending[n] = [5, 0.0]
            if n in pending:
                pending[n][1] = max(pending[n][1], touch[i])
                pending[n][0] -= 1
                if pending[n][0] <= 0:
                    impacts.append(pending.pop(n)[1] / W_FOOT)
        prev_on = {n: bool(on[i]) for i, n in enumerate(LEGS)}
        prev_q, prev_acc, prev_feet = qt.copy(), acc, feet.copy()
        if video and k % 2 == 0:
            if renderer is None:
                renderer = mujoco.Renderer(m, 480, 720)
                cam = mujoco.MjvCamera()
                cam.distance, cam.azimuth, cam.elevation = 1.6, 140, -22
            cam.lookat[:] = d.qpos[:3]
            renderer.update_scene(d, cam)
            g = getattr(w, "gait_key", "")
            frames.append(_overlay(renderer.render(), f"{spec.kind} | {controller} | marcha {GAITS[g].name if g else ''}",
                                   f"x = {d.qpos[0]:.2f} / {goal} m | inclinación {log['tilt'][-1]:.1f}°"))
        if d.qpos[0] >= goal:
            reached = True
            break
    if video and frames:
        import imageio
        imageio.mimsave(video, frames, fps=int(1 / (2 * CTRL_DT)))
    L = {k: np.array(v) for k, v in log.items()}
    T = L["t"][-1] if len(L["t"]) else 0.0
    dist = max(d.qpos[0], 0.0)
    fin = lambda a: a[np.isfinite(a)]
    res = dict(kind=spec.kind, seed=spec.seed, controller=controller, reached=reached, fell=fell,
               progress=dist / goal, speed=dist / T if T > 0 else 0.0,
               ssm_min=fin(L["ssm"]).min() if len(fin(L["ssm"])) else np.nan,
               nesm_min=fin(L["nesm"]).min() if len(fin(L["nesm"])) else np.nan,
               few_feet=np.mean(~np.isfinite(L["ssm"])) if len(L["ssm"]) else np.nan,
               tilt_max=L["tilt"].max() if len(L["tilt"]) else np.nan,
               shin_hits=int(np.sum(np.diff(np.r_[0, L["shin"]]) > 0)) if len(L["shin"]) else 0,
               forbidden=forbidden,
               cot=np.sum(L["power"]) * CTRL_DT / (mass * 9.81 * dist) if dist > 0.1 else np.nan,
               stats=getattr(w, "stats", {}),
               smooth=smoothness_summary(L, impacts))
    if not quiet:
        print(res)
    return res
