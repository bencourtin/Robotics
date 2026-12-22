"""Controlador de locomoción CLÁSICO (sin aprendizaje) para el cangrejo.

Por cada ciclo de control (100 Hz):
  1. Generador de marcha: un OSCILADOR DE FASE por pata (estilo CPG). Cada pata sigue a un
     reloj de referencia con su desfase objetivo; si la marcha cambia, cada pata se acelera
     o frena un poco hasta alcanzar el nuevo desfase (1-2 ciclos), y β cambia gradualmente.
     Así se puede cambiar de marcha en movimiento sin saltos de fase.
     gait="auto": elige onda / tetrápodo / trípode según la velocidad (gait.select_gait).
     PERMISO DE DESPEGUE: una pata solo se levanta si las que quedan apoyadas forman un
     polígono con margen >= SSM_LIFT; si no, espera (su oscilador se retiene). Imprescindible
     durante los cambios de marcha, cuando el reajuste de fases puede juntar patas en el aire.
  2. Trayectoria del pie (marco del torso), a partir del comando (vx, vy, wz):
       - APOYO: el pie se mueve en sentido contrario al cuerpo, v_pie = -(v + ω × p),
         integrado en cada ciclo (así queda "quieto" respecto al suelo).
       - VUELO: curva de Hermite desde donde despegó hasta p_nominal + u/2, que empieza y
         termina con la velocidad del apoyo ("ground speed matching"), más altura de paso.
         u = (v + ω × p)·t_apoyo = desplazamiento del cuerpo durante un apoyo.
  3. Control de contacto con los sensores touch de los pies:
       - contacto TEMPRANO (obstáculo): si toca el suelo en la bajada del vuelo, se queda
         ahí y pasa a apoyo -> se adapta a la altura del terreno.
       - contacto TARDÍO (hueco): si empieza el apoyo sin tocar, sigue bajando el pie.
  4. Estabilidad: centra el CoM sobre el polígono de apoyo desplazando las posiciones
     nominales de los pies (el CoM está 5.7 cm adelantado por los brazos).
  5. Nivelación con la IMU: corrige alabeo y cabeceo subiendo/bajando pies (control integral).
  6. Regulación de altura: con 6 apoyos el reparto de carga es indeterminado; sin esto, la
     búsqueda de suelo hace "trinquete" (unos pies bajan de más y otros quedan colgando).
     Se devuelve la altura media de los pies apoyados a la nominal, moviendo todos a la vez.
  7. IK analítica (kinematics.py) -> objetivos articulares y su velocidad (feedforward)
     -> servos (servo.py, 500 Hz).
  8. Feedforward de carga: tau_ff = g(q) - Jᵀ·F, con F medida por el sensor del pie y J el
     jacobiano de NUESTRA cinemática. El servo aporta el torque de sostener el cuerpo y su PD
     solo corrige errores. Sin esto, la flexibilidad del PD (kp finito) acortaba el paso:
     el trípode (3 patas cargando 81 N) lograba solo el 84 % de la velocidad pedida.

Uso:
    uv run python -m robot_learning.crab.classic --gait tripod --cmd 0.2 0 0 --video runs/tripode.mp4
    uv run python -m robot_learning.crab.classic --gait wave --cmd 0 0.05 0 --terrain 0.03
"""
from __future__ import annotations

import argparse
import os

import mujoco
import numpy as np

from . import kinematics as K
from .gait import GAITS, LEGS, MAX_STRIDE, SWING_TIME, select_gait, swing_profile
from .model import LEG_LIMITS, STAND, build_xml, stand_ctrl
from .servo import Servos, place_standing
from .stability import stability_margin

CTRL_DT = 0.01          # control a 100 Hz (5 pasos de física)
TOUCH_N = 3.0           # N: umbral para considerar un pie apoyado
SEARCH_SPEED = 0.15     # m/s: velocidad con que baja un pie que no encontró suelo
SEARCH_MAX = 0.04       # m: cuánto puede bajar de más buscando suelo
CMD_ACCEL = 0.5         # m/s² (y rad/s²): rampa del comando para no arrancar a golpes
KI_LEVEL = 1.0          # ganancia integral de la nivelación
K_HEIGHT = 2.0          # 1/s: regulación de la altura media de los pies apoyados
# Osciladores de fase (permiten cambiar de marcha sin saltos):
BETA_RATE = 0.5         # 1/s: velocidad de cambio del duty factor β
SSM_LIFT = 0.03         # m: margen mínimo que deben dejar las patas apoyadas para que otra despegue
K_PHASE = 1.2           # ganancia del acoplamiento de fase (por ciclo)
PHASE_RATE_MAX = 0.3    # cada pata puede ir como mucho ±30 % más rápida/lenta que la referencia


def hermite(ps, pe, vs, ve, sigma):
    """Curva de Hermite cúbica entre ps y pe con velocidades (ya escaladas a σ) vs y ve."""
    h00, h10 = 2 * sigma**3 - 3 * sigma**2 + 1, sigma**3 - 2 * sigma**2 + sigma
    h01, h11 = -2 * sigma**3 + 3 * sigma**2, sigma**3 - sigma**2
    return h00 * ps + h10 * vs + h01 * pe + h11 * ve


def load_feedforward(servos, d, leg_ids: dict, forces_body: dict) -> np.ndarray:
    """Feedforward de carga: tau = g(q) - Jᵀ·F para cada pata (F = fuerza del suelo sobre el pie,
    en el marco del torso). El servo aporta el torque de sostener el cuerpo; su PD solo corrige."""
    tau = np.zeros(servos.m.nu)
    qa, _ = servos.state(d)
    for n, F in forces_body.items():
        ids = leg_ids[n]
        J = K.leg_jacobian(n, qa[ids])
        tau[ids] = d.qfrc_bias[servos.dof[ids]] - J.T @ F
    return tau


class ClassicWalker:
    def __init__(self, model: mujoco.MjModel, gait: str = "tripod", lift: float = 0.04,
                 adapt: bool = True, level: bool = True, com_shift: bool = True, load_ff: bool = True):
        self.m = model
        self.servos = Servos(model)
        self.auto = gait == "auto"
        self.gait0 = "wave" if self.auto else gait
        self.lift, self.adapt, self.level, self.com_shift, self.load_ff = lift, adapt, level, com_shift, load_ff
        names = self.servos.names
        self.leg_ids = {n: [names.index(f"{n}_{j}") for j in ("hip", "knee1", "knee2")] for n in LEGS}
        self.p0 = {n: K.leg_fk(n, STAND) for n in LEGS}
        self.lo = np.array([LEG_LIMITS[j][0] for j in ("hip", "knee1", "knee2")])
        self.hi = np.array([LEG_LIMITS[j][1] for j in ("hip", "knee1", "knee2")])

    def reset(self, d: mujoco.MjData) -> None:
        self.t = 0.0
        self.gait_key = self.gait0
        self.gait = GAITS[self.gait_key]
        self.beta = self.gait.beta
        self.phi = {n: float(self.gait.offsets[n]) for n in LEGS}   # fase de cada pata (sin envolver)
        self.phi_ref = 0.0
        self.switches = []                                            # (t, de, a)
        self.cmd = np.zeros(3)
        # Desplazamiento de los pies para centrar el CoM (en el marco del torso).
        R = d.xmat[1].reshape(3, 3)
        com = R.T @ (d.subtree_com[1] - d.xpos[1])
        shift = np.array([com[0], com[1], 0.0]) if self.com_shift else np.zeros(3)
        self.p_nom = {n: self.p0[n] + shift for n in LEGS}
        self.foot = {n: self.p_nom[n].copy() for n in LEGS}
        self.in_swing = {n: False for n in LEGS}
        self.swing_start = {n: self.foot[n].copy() for n in LEGS}
        self.touched = {n: True for n in LEGS}
        self.searching = {n: False for n in LEGS}
        self.ix = self.iy = 0.0
        self.ik_clips = 0
        self.saturated = False
        self.q_target = stand_ctrl()
        self.qd_target = np.zeros(len(self.q_target))
        self.tau_ff = np.zeros(len(self.q_target))
        if hasattr(self, "_q_prev"):
            del self._q_prev

    def touch(self, d) -> np.ndarray:
        return np.array([d.sensor(f"{n}_touch").data[0] for n in LEGS])

    def control(self, d: mujoco.MjData, cmd_target) -> np.ndarray:
        dt = CTRL_DT
        # Rampa del comando.
        self.cmd += np.clip(np.asarray(cmd_target, float) - self.cmd, -CMD_ACCEL * dt, CMD_ACCEL * dt)
        # Saturación: si algún pie tendría que dar un paso más largo que MAX_STRIDE, se escala el
        # comando entero (mantiene la dirección del movimiento).
        cmd = self.cmd.copy()
        body_v = lambda p, c: np.array([c[0] - c[2] * p[1], c[1] + c[2] * p[0], 0.0])  # v + ω × p
        foot_speed = max(np.linalg.norm(body_v(self.p_nom[n], cmd)) for n in LEGS)
        # Cambio de marcha automático: se decide con el comando OBJETIVO (no el de la rampa), así
        # la transición empieza en cuanto cambia el pedido, mientras el cuerpo todavía acelera.
        if self.auto:
            ct = np.asarray(cmd_target, float)
            demand = max(np.linalg.norm(body_v(self.p_nom[n], ct)) for n in LEGS)
            new = select_gait(self.gait_key, demand)
            if new != self.gait_key:
                self.switches.append((self.t, self.gait_key, new))
                self.gait_key, self.gait = new, GAITS[new]
        # β avanza gradualmente hacia el de la marcha objetivo; el periodo sale de β con el
        # tiempo de vuelo fijo (T = vuelo / (1 - β)).
        self.beta += np.clip(self.gait.beta - self.beta, -BETA_RATE * dt, BETA_RATE * dt)
        T = SWING_TIME / (1.0 - self.beta)
        ts = self.beta * T
        need = foot_speed * ts
        self.saturated = need > MAX_STRIDE
        if self.saturated:
            cmd *= MAX_STRIDE / need
        self.t += dt
        touch = self.touch(d)

        # Osciladores: la referencia avanza a 1/T; cada pata corrige su desfase hacia el objetivo.
        self.phi_ref += dt / T
        for n in LEGS:
            e = (self.gait.offsets[n] - (self.phi[n] - self.phi_ref) + 0.5) % 1.0 - 0.5   # error en (-0.5, 0.5]
            self.phi[n] += dt / T * (1.0 + np.clip(K_PHASE * e, -PHASE_RATE_MAX, PHASE_RATE_MAX))

        R = d.xmat[1].reshape(3, 3)
        com_t = (R.T @ (d.subtree_com[1] - d.xpos[1]))[:2]           # CoM en el marco del torso
        self.lift_delays = getattr(self, "lift_delays", 0)
        for i, n in enumerate(LEGS):
            pn = self.p_nom[n]
            frac = self.phi[n] % 1.0
            swing = frac < 1.0 - self.beta
            if swing and not self.in_swing[n]:
                # Permiso de despegue: ¿las patas que quedarían apoyadas sostienen el CoM con margen?
                support = [self.foot[k][:2] for k in LEGS if k != n and (not self.in_swing[k] or self.touched[k])]
                if len(support) < 3 or stability_margin(com_t, np.array(support)) < SSM_LIFT:
                    self.phi[n] = np.floor(self.phi[n]) - 1e-6      # retener justo antes del despegue
                    frac, swing = self.phi[n] % 1.0, False
                    self.lift_delays += 1
            sigma = frac / (1.0 - self.beta) if swing else (frac - (1.0 - self.beta)) / self.beta
            v_foot = -body_v(self.foot[n], cmd)
            if swing:
                if not self.in_swing[n]:                    # despegue
                    self.in_swing[n] = True
                    self.swing_start[n] = self.foot[n].copy()
                    self.touched[n] = False
                if self.touched[n]:                          # tocó antes: ya es apoyo
                    self.foot[n] += v_foot * dt
                    continue
                _, zr = swing_profile(sigma)
                pe = pn + body_v(pn, cmd) * ts / 2           # punto de apoyo objetivo
                ps = self.swing_start[n]
                # "Ground speed matching": curva de Hermite cúbica en horizontal que empieza y
                # termina con la velocidad del APOYO (-v respecto al cuerpo). Así el pie aterriza
                # ya moviéndose con el suelo: no hay salto de velocidad que el servo no pueda seguir.
                tsw = SWING_TIME
                vs = -body_v(pn, cmd) * tsw                  # velocidad del apoyo, escalada a σ
                p = hermite(ps, pe, vs, vs, sigma)
                p[2] = ps[2] + (pe[2] - ps[2]) * (3 * sigma**2 - 2 * sigma**3) + self.lift * zr
                if self.adapt and sigma > 0.5 and touch[i] > TOUCH_N:
                    self.touched[n] = True                   # contacto temprano: obstáculo
                self.foot[n] = p
            else:
                if self.in_swing[n]:                         # aterrizaje programado
                    self.in_swing[n] = False
                    self.searching[n] = self.adapt and not self.touched[n] and touch[i] <= TOUCH_N
                self.foot[n] += v_foot * dt
                if self.searching[n]:                        # contacto tardío: buscar suelo
                    if touch[i] > TOUCH_N or self.foot[n][2] < pn[2] - SEARCH_MAX:
                        self.searching[n] = False
                    else:
                        self.foot[n][2] -= SEARCH_SPEED * dt
                elif self.adapt and touch[i] < TOUCH_N and self.foot[n][2] > pn[2] - SEARCH_MAX:
                    # Pie en apoyo que se quedó sin carga (otro pie lo "levantó"): seguir bajando despacio.
                    self.foot[n][2] -= 0.3 * SEARCH_SPEED * dt

        # Regulación de altura: llevar la altura media de los pies apoyados a la nominal.
        stance = [n for n in LEGS if not self.in_swing[n] or self.touched[n]]
        if self.adapt and stance:
            e = np.mean([self.foot[n][2] - self.p_nom[n][2] for n in stance])
            dz = -K_HEIGHT * e * dt
            for n in LEGS:
                self.foot[n][2] += dz
                self.swing_start[n][2] += dz

        # Nivelación: gravedad en el marco del torso. g_b.x > 0 = morro abajo; g_b.y > 0 = lado izquierdo abajo.
        if self.level:
            R = d.xmat[1].reshape(3, 3)
            gb = R.T @ np.array([0, 0, -1.0])
            self.ix = np.clip(self.ix + KI_LEVEL * gb[0] * dt, -0.2, 0.2)
            self.iy = np.clip(self.iy + KI_LEVEL * gb[1] * dt, -0.2, 0.2)

        q = stand_ctrl()
        # Feedforward de carga (con el estado ACTUAL de las patas y la fuerza medida en cada pie).
        self.tau_ff[:] = 0.0
        if self.load_ff:
            R = d.xmat[1].reshape(3, 3)
            # Normal ≈ vertical, llevada al marco del torso.
            self.tau_ff = load_feedforward(self.servos, d, self.leg_ids,
                                           {n: R.T @ np.array([0.0, 0.0, touch[i]]) for i, n in enumerate(LEGS)})
        for n in LEGS:
            p = self.foot[n].copy()
            # Bajar los pies del lado que está alto (lo extiende) y subir los del lado bajo.
            p[2] -= self.ix * p[0] + self.iy * p[1]
            res = K.leg_ik(n, p)
            if not res.ok:
                self.ik_clips += 1
            q[self.leg_ids[n]] = np.clip(res.q, self.lo, self.hi)
        # Velocidad objetivo por diferencias finitas (feedforward para los servos).
        self.qd_target = (q - self._q_prev) / dt if hasattr(self, "_q_prev") else np.zeros_like(q)
        self._q_prev = q
        # (Se probó anticipar el objetivo para compensar el retraso del servo: empeoraba,
        # porque amplifica los saltos de velocidad. Lo que funcionó fue la trayectoria Hermite.)
        self.q_target = q
        return q


def run(gait="tripod", cmd=(0.1, 0, 0), seconds=10.0, terrain_h=0.0, adapt=True, level=True,
        com_shift=True, lift=None, video=None, seed=0, quiet=False):
    """Simula una marcha y devuelve métricas. Descarta los primeros 2 s (arranque)."""
    if video:
        os.environ.setdefault("MUJOCO_GL", "egl")
    m = mujoco.MjModel.from_xml_string(build_xml(with_object=False, terrain_h=terrain_h, terrain_seed=seed))
    d = mujoco.MjData(m)
    lift = lift if lift is not None else (0.05 if terrain_h > 0 else 0.04)
    w = ClassicWalker(m, gait, lift=lift, adapt=adapt, level=level, com_shift=com_shift)
    place_standing(m, d)
    w.servos.step(d, stand_ctrl(), 250)
    w.reset(d)
    nsub = int(round(CTRL_DT / m.opt.timestep))
    mass = m.body_mass[1:].sum()
    foot_g = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot") for n in LEGS]
    prev_feet = np.array([d.geom_xpos[g].copy() for g in foot_g])
    log = {k: [] for k in ("vx", "vy", "wz", "ssm", "ssm_meas", "power", "slip", "roll", "pitch", "nfeet", "z",
                           "cx", "cy", "cw", "gait", "t")}
    cmd_fn = cmd if callable(cmd) else (lambda t, c=tuple(cmd): c)
    frames, renderer, fell, sat = [], None, False, 0
    steps = int(seconds / CTRL_DT)
    for k in range(steps):
        c = np.asarray(cmd_fn(k * CTRL_DT), float)
        q = w.control(d, c)
        w.servos.step(d, q, nsub, tau_ff=w.tau_ff, qd_target=w.qd_target)
        sat += w.saturated
        feet = np.array([d.geom_xpos[g].copy() for g in foot_g])
        touch = w.touch(d)
        R = d.xmat[1].reshape(3, 3)
        gb = R.T @ np.array([0, 0, -1.0])
        if d.qpos[2] < 0.10 or gb[2] > -0.7:
            fell = True
            break
        if k * CTRL_DT >= 2.0:
            vb = d.sensor("imu_vel").data
            log["vx"].append(vb[0]); log["vy"].append(vb[1]); log["wz"].append(d.sensor("imu_gyro").data[2])
            on = touch > TOUCH_N
            log["nfeet"].append(on.sum())
            # Margen de estabilidad con las patas PROGRAMADAS en apoyo (definición clásica)...
            planned = np.array([not w.in_swing[n] or w.touched[n] for n in LEGS])
            log["ssm"].append(stability_margin(d.subtree_com[1][:2], feet[planned, :2]))
            # ...y con las que el sensor ve cargadas (en el instante del aterrizaje pueden ser menos).
            log["ssm_meas"].append(stability_margin(d.subtree_com[1][:2], feet[on, :2]) if on.sum() >= 3 else -np.inf)
            qd = d.qvel[w.servos.vadr[:18]]
            log["power"].append(np.sum(np.abs(d.actuator_force[:18] * qd)))
            # Deslizamiento: pie apoyado que se mueve sobre el suelo a más de 5 cm/s.
            sp = np.linalg.norm((feet - prev_feet)[:, :2], axis=1) / CTRL_DT
            log["slip"].append(np.mean(sp[on] > 0.05) if on.any() else 0.0)
            log["roll"].append(np.degrees(np.arcsin(np.clip(gb[1], -1, 1))))
            log["pitch"].append(np.degrees(np.arcsin(np.clip(gb[0], -1, 1))))
            log["z"].append(d.qpos[2])
            log["cx"].append(c[0]); log["cy"].append(c[1]); log["cw"].append(c[2])
            log["gait"].append(w.gait_key); log["t"].append(k * CTRL_DT)
        prev_feet = feet
        if video and k % 2 == 0:
            if renderer is None:
                renderer = mujoco.Renderer(m, 480, 640)
                cam = mujoco.MjvCamera()
                cam.distance, cam.azimuth, cam.elevation = 1.5, 135, -25
            cam.lookat[:] = d.qpos[:3]
            renderer.update_scene(d, cam)
            frames.append(_overlay(renderer.render(), f"marcha: {GAITS[w.gait_key].name}  (β={w.beta:.2f})",
                                   f"pedido {c[0]:+.2f} {c[1]:+.2f} m/s  |  real {d.sensor('imu_vel').data[0]:+.2f} {d.sensor('imu_vel').data[1]:+.2f} m/s"))
    if video and frames:
        import imageio
        imageio.mimsave(video, frames, fps=int(1 / (2 * CTRL_DT)))
    L = {k: np.array(v) for k, v in log.items()}
    v = np.array([L["vx"].mean(), L["vy"].mean(), L["wz"].mean()]) if len(L["vx"]) else np.full(3, np.nan)
    speed = np.hypot(v[0], v[1])
    C = np.stack([L["cx"], L["cy"], L["cw"]], 1) if len(L["cx"]) else np.zeros((0, 3))
    V = np.stack([L["vx"], L["vy"], L["wz"]], 1) if len(L["vx"]) else np.zeros((0, 3))
    dist = np.sum(np.hypot(L["vx"], L["vy"])) * CTRL_DT if len(L["vx"]) else 0.0
    res = dict(
        gait="auto" if gait == "auto" else GAITS[gait].name, cmd=C.mean(0) if len(C) else np.zeros(3), v=v, fell=fell,
        err=np.linalg.norm(v - C.mean(0)) if len(C) else np.nan,
        err_t=np.mean(np.linalg.norm((V - C)[:, :2], axis=1)) if len(C) else np.nan,   # error medio instantáneo
        energy=np.sum(L["power"]) * CTRL_DT if len(L["power"]) else np.nan,
        cot_total=(np.sum(L["power"]) * CTRL_DT / (mass * 9.81 * dist)) if dist > 0.05 else np.nan,
        switches=w.switches, log=L,
        ssm_min=L["ssm"].min() if len(L["ssm"]) else np.nan,
        ssm_mean=L["ssm"].mean() if len(L["ssm"]) else np.nan,
        unstable=np.mean(L["ssm"] < 0) if len(L["ssm"]) else np.nan,
        few_feet=np.mean(L["nfeet"] < 3) if len(L["nfeet"]) else np.nan,
        power=L["power"].mean() if len(L["power"]) else np.nan,
        cot=(L["power"].mean() / (mass * 9.81 * speed)) if speed > 0.01 else np.nan,
        slip=L["slip"].mean() if len(L["slip"]) else np.nan,
        tilt=np.sqrt(np.mean(L["roll"] ** 2 + L["pitch"] ** 2)) if len(L["roll"]) else np.nan,
        ik_clips=w.ik_clips, saturated=sat / max(1, steps),
    )
    if not quiet:
        print_result(res)
        if video:
            print(f"video: {video}")
    return res


def _overlay(img, *lines):
    """Escribe texto sobre un fotograma (para los videos)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        dr.rectangle([6, 6 + 22 * i, 14 + 7 * len(line), 26 + 22 * i], fill=(0, 0, 0))
        dr.text((10, 9 + 22 * i), line, fill=(255, 255, 255))
    return np.asarray(im)


def print_result(r):
    ik = f" | IK fuera de rango {r['ik_clips']}" if r["ik_clips"] else ""
    sat = f" | comando saturado {100 * r['saturated']:.0f} %" if r["saturated"] > 0.01 else ""
    print(f"{r['gait']:<10} cmd {np.round(r['cmd'], 2)} -> logrado {np.round(r['v'], 3)} | error {r['err']:.3f}"
          f" | SSM mín {100*r['ssm_min']:.1f} cm, medio {100*r['ssm_mean']:.1f} cm, <3 pies cargados {100*r['few_feet']:.1f} %"
          f" | potencia {r['power']:.1f} W, CoT {r['cot']:.2f} | desliz. {100*r['slip']:.1f} % | inclin. {r['tilt']:.1f}°"
          f"{' | CAYÓ' if r['fell'] else ''}{ik}"
          f"{sat}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="tripod", choices=list(GAITS) + ["auto"])
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.1, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--terrain", type=float, default=0.0, help="altura máx. de las baldosas (m)")
    ap.add_argument("--no-adapt", action="store_true", help="desactiva el control de contacto")
    ap.add_argument("--no-level", action="store_true", help="desactiva la nivelación con la IMU")
    ap.add_argument("--no-com-shift", action="store_true", help="no centrar el CoM")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    run(a.gait, a.cmd, a.seconds, a.terrain, not a.no_adapt, not a.no_level, not a.no_com_shift, video=a.video)


if __name__ == "__main__":
    main()
