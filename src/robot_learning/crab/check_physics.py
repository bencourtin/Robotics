"""Pruebas del modelado físico del cangrejo, comparando contra cálculos a mano.

  [1] Presupuesto de masas, centro de masas e inercia total.
  [2] Estática de pie: suma de fuerzas en los pies = m·g; torques vs. capacidad del servo;
      torques medidos vs. predicción tau = g(q) - Jᵀ·F con NUESTRA cinemática.
  [3] Prueba de caída: rebote, penetración del pie en el suelo y tiempo de asentamiento.
  [4] Plano inclinado: ángulo en que desliza o vuelca vs. predicción
      (desliza: tan θ = μ;  vuelca: tan θ = distancia CoM→borde del polígono de apoyo / altura CoM).
  [5] Respuesta escalón del servo: tiempo de subida, sobrepaso, velocidad máx. vs. ω0.
  [6] Autocolisiones: qué piezas pueden chocar entre sí (posturas aleatorias).
  [7] Sensores: IMU, encoders y touch contra el estado real de la simulación.

Uso:
    uv run python -m robot_learning.crab.check_physics
"""
from collections import Counter

import mujoco
import numpy as np

from . import kinematics as K
from .model import ARM_LIMITS, LEG_LIMITS, build_xml, stand_ctrl
from .servo import Servos, place_standing

G = 9.81
rng = np.random.default_rng(0)


def new():
    m = mujoco.MjModel.from_xml_string(build_xml(with_object=False))
    d = mujoco.MjData(m)
    return m, d, Servos(m)


def stand(m, d, sv, secs=2.0):
    place_standing(m, d)
    sv.step(d, stand_ctrl(), int(secs / m.opt.timestep))


def body(m, n):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)


def robot_mass(m):
    return m.body_mass[1:].sum()


def touch(d):
    return np.array([d.sensor(f"{s}{i}_touch").data[0] for s in "LR" for i in range(3)])


# ------------------------------------------------------------------ [1]
def test_mass(m, d):
    print("[1] Presupuesto de masas e inercias")
    groups = Counter()
    for b in range(1, m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        groups["torso (chasis+batería+electrónica+8 servos)" if n == "torso" else
               ("brazos (2)" if n.startswith("arm") else "patas (6)")] += m.body_mass[b]
    for k, v in groups.items():
        print(f"    {k:<46} {v:5.2f} kg")
    M = robot_mass(m)
    print(f"    {'TOTAL':<46} {M:5.2f} kg   (peso {M*G:.1f} N)")
    mujoco.mj_forward(m, d)
    R, p0 = d.xmat[1].reshape(3, 3), d.xpos[1]
    com = R.T @ (d.subtree_com[1] - p0)
    print(f"    centro de masas en el marco del torso: x={com[0]*100:+.1f} cm, y={com[1]*100:+.1f} cm, z={com[2]*100:+.1f} cm")
    # Inercia total respecto al CoM (teorema de Steiner sobre todos los cuerpos), en ejes del torso.
    I = np.zeros((3, 3))
    for b in range(1, m.nbody):
        Rb = d.ximat[b].reshape(3, 3)
        Ib = Rb @ np.diag(m.body_inertia[b]) @ Rb.T
        r = d.xipos[b] - d.subtree_com[1]
        I += Ib + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    I = R.T @ I @ R
    print(f"    inercia total en el CoM (roll, pitch, yaw): {np.round(np.diag(I), 3)} kg·m²")
    return com


# ------------------------------------------------------------------ [2]
def foot_force_torso(m, d, foot_geom):
    """Fuerza total del suelo sobre un pie, en el marco del torso."""
    f = np.zeros(3)
    c6 = np.zeros(6)
    for k in range(d.ncon):
        con = d.contact[k]
        if foot_geom not in (con.geom1, con.geom2):
            continue
        mujoco.mj_contactForce(m, d, k, c6)
        fw = con.frame.reshape(3, 3).T @ c6[:3]  # del marco del contacto al mundo
        # La normal va de geom1 a geom2: la fuerza actúa en +normal sobre geom2.
        f += fw if con.geom2 == foot_geom else -fw
    return d.xmat[1].reshape(3, 3).T @ f


def leg_jacobian(n, q, eps=1e-6):
    J = np.zeros((3, 3))
    for i in range(3):
        dq = np.zeros(3); dq[i] = eps
        J[:, i] = (K.leg_fk(n, q + dq) - K.leg_fk(n, q - dq)) / (2 * eps)
    return J


def test_static(m, d, sv):
    print("[2] Estática de pie")
    stand(m, d, sv, 3.0)
    t = touch(d)
    W = robot_mass(m) * G
    print(f"    Σ sensores touch = {t.sum():.1f} N   vs  m·g = {W:.1f} N   (error {100*(t.sum()-W)/W:+.1f} %)")
    print(f"    reparto por pie [L0 L1 L2 R0 R1 R2]: {np.round(t, 1)} N")
    names = sv.names
    tau = d.actuator_force
    for j in ("hip", "knee1", "knee2"):
        v = np.array([tau[names.index(f"{n}_{j}")] for n in K.LEG_NAMES])
        print(f"    torque {j:<5}: máx |τ| = {np.abs(v).max():.2f} N·m  ({100*np.abs(v).max()/10:.0f} % del torque de bloqueo)")
    # Estática: tau_act = qfrc_bias - Jᵀ·F_suelo (gravedad de la pata menos lo que empuja el suelo).
    errs = []
    for n in K.LEG_NAMES:
        ids = [names.index(f"{n}_{j}") for j in ("hip", "knee1", "knee2")]
        q, _ = sv.state(d)
        J = leg_jacobian(n, q[ids])
        F = foot_force_torso(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot"))
        pred = d.qfrc_bias[sv.dof[ids]] - J.T @ F
        errs.append(np.abs(pred - tau[ids]).max())
    print(f"    τ medido vs τ = g(q) - Jᵀ·F (cinemática propia): diferencia máx {max(errs):.3f} N·m"
          f"  (la fricción seca de 0.10 N·m explica diferencias de ese orden)")


# ------------------------------------------------------------------ [3]
def test_drop(m, d, sv):
    print("[3] Prueba de caída (torso desde 0.40 m = pies 19 cm sobre el suelo, servos sosteniendo la postura)")
    place_standing(m, d, z_extra=0.40 - 0.2093)  # misma postura, pero 19 cm más arriba
    target = stand_ctrl()
    zs, pen, acc = [], 0.0, 0.0
    foot_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot") for n in K.LEG_NAMES}
    for _ in range(int(3.0 / m.opt.timestep)):
        sv.step(d, target)
        zs.append(d.qpos[2])
        acc = max(acc, np.linalg.norm(d.sensor("imu_acc").data))
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 in foot_ids or c.geom2 in foot_ids:
                pen = max(pen, -c.dist)
    zs = np.array(zs)
    zf = zs[-1]
    first = np.argmax(zs < zs[0] - 0.19)  # ~ momento del impacto (los pies estaban 19 cm arriba)
    zmin = zs[first:].min()
    rebote = max(zs[first + np.argmin(zs[first:]):].max() - zf, 0.0)  # sobrepaso sobre la altura final
    settled = np.where(np.abs(zs - zf) > 0.002)[0]
    t_settle = (settled[-1] + 1) * m.opt.timestep if len(settled) else 0.0
    print(f"    altura final {zf:.3f} m | mínimo {zmin:.3f} m (hundimiento {100*(zf-zmin):.1f} cm) | rebote sobre la altura final {100*rebote:.1f} cm")
    pen_static = max([-d.contact[k].dist for k in range(d.ncon)] + [0])
    print(f"    penetración pie-suelo: estática {1000*pen_static:.1f} mm, máx en el impacto {1000*pen:.1f} mm | aceleración pico IMU {acc/G:.1f} g | asentado (±2 mm) a los {t_settle:.2f} s")


# ------------------------------------------------------------------ [4]
def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _hull(P):
    P = sorted(map(tuple, P))
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and _cross2(np.subtract(h[-1], h[-2]), np.subtract(p, h[-2])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def _ray_to_hull(c, u, H):
    """Distancia desde c en dirección u hasta el borde del polígono convexo H."""
    best = np.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        M = np.array([u, -e]).T
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        t, s = np.linalg.solve(M, a - c)
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return best


def test_slope(m, d, sv):
    print("[4] Plano inclinado (se inclina la gravedad 1°/0.4 s; equivale a inclinar el suelo)")
    mu = 1.2
    print(f"    predicción deslizamiento: atan(μ={mu}) = {np.degrees(np.arctan(mu)):.0f}°")
    for label, u in (("cuesta abajo hacia el FRENTE", np.array([1.0, 0, 0])),
                     ("cuesta abajo hacia ATRÁS", np.array([-1.0, 0, 0])),
                     ("cuesta abajo hacia un LADO", np.array([0, -1.0, 0]))):
        stand(m, d, sv, 2.0)
        feet = np.array([d.geom(f"{n}_foot").xpos[:2] for n in K.LEG_NAMES])
        com = d.subtree_com[1].copy()
        h = com[2] - (feet[:, 0] * 0).mean()  # altura del CoM sobre el suelo (z=0)
        dist = _ray_to_hull(com[:2], u[:2], _hull(feet))
        pred_tip = np.degrees(np.arctan(dist / h))
        feet0 = np.array([d.geom(f"{n}_foot").xpos[:2] for n in K.LEG_NAMES])
        torso0 = d.qpos[:2].copy()
        event, ang = "nada hasta 70°", None
        for deg in range(0, 71):
            th = np.radians(deg)
            m.opt.gravity[:] = G * (np.sin(th) * u - np.cos(th) * np.array([0, 0, 1.0]))
            sv.step(d, stand_ctrl(), int(0.4 / m.opt.timestep))
            n_touch = (touch(d) > 1.0).sum()
            tilt = np.degrees(np.arccos(np.clip(d.xmat[1].reshape(3, 3)[2, 2], -1, 1)))
            if n_touch <= 3 or tilt > 20:
                event, ang = "VUELCA", deg
                break
            # Deslizar = los pies se mueven SOBRE el suelo (el torso se mueve también por la
            # flexibilidad de los servos, eso no es deslizar).
            feet_now = np.array([d.geom(f"{n}_foot").xpos[:2] for n in K.LEG_NAMES])
            if np.linalg.norm(feet_now - feet0, axis=1).max() > 0.01:
                event, ang = "DESLIZA", deg
                break
            shift = np.linalg.norm(d.qpos[:2] - torso0)
        m.opt.gravity[:] = [0, 0, -G]
        print(f"    {label:<30} → {event}{f' a {ang}°' if ang is not None else ''}"
              f"   (predicción vuelco: {pred_tip:.0f}°, CoM a {100*dist:.0f} cm del borde y {100*h:.0f} cm de alto;"
              f" el torso ya se había desplazado {100*shift:.1f} cm por flexión)")


# ------------------------------------------------------------------ [5]
def test_servo_step(m, d, sv):
    print("[5] Respuesta escalón del servo de cadera (pata L0 levantada 5 cm, robot sobre 5 patas)")
    for amp in (0.3, 1.0):
        stand(m, d, sv, 2.0)
        names = sv.names
        ids = [names.index(f"L0_{j}") for j in ("hip", "knee1", "knee2")]
        hip = ids[0]
        tgt = stand_ctrl()
        tgt[ids] = K.leg_ik("L0", K.leg_fk("L0", tgt[ids]) + [0, 0, 0.05]).q
        start = -amp / 2
        tgt[hip] = start
        sv.step(d, tgt, int(1.5 / m.opt.timestep))
        tgt[hip] = start + amp
        q, qd, tau = [], [], []
        for _ in range(int(1.0 / m.opt.timestep)):
            sv.step(d, tgt)
            qq, vv = sv.state(d)
            q.append(qq[hip]); qd.append(vv[hip]); tau.append(d.actuator_force[hip])
        q = (np.array(q) - start) / amp  # normalizado 0 -> 1
        t10, t90 = np.argmax(q > 0.1), np.argmax(q > 0.9)
        print(f"    escalón {amp:.1f} rad: subida 10-90 % {1000*(t90-t10)*m.opt.timestep:.0f} ms | sobrepaso {100*max(q.max()-1, 0):.0f} %"
              f" | error final {abs(1-q[-1])*amp*1000:.1f} mrad | vel. máx {np.abs(qd).max():.2f} rad/s (ω0 = 6) | torque máx {np.abs(tau).max():.1f} N·m (bloqueo 10)")


# ------------------------------------------------------------------ [6]
def test_self_collision(m, d):
    print("[6] Autocolisiones (3000 posturas aleatorias dentro de los límites, robot en el aire)")
    joints = {}
    for n in K.LEG_NAMES:
        for j in LEG_LIMITS:
            joints[f"{n}_{j}"] = LEG_LIMITS[j]
    for a in ("armL", "armR"):
        for j in ARM_LIMITS:
            joints[f"{a}_{j}"] = ARM_LIMITS[j]
    adr = {k: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)] for k in joints}

    def pairs():
        out = set()
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in (c.geom1, c.geom2))
            if "world" in (b1, b2):
                continue
            # Agrupar por tipo de pieza (L0_tibia -> pata_tibia) para leer el resumen.
            norm = lambda b: ("pata_" + b.split("_")[1]) if b[0] in "LR" and b[1].isdigit() else \
                             ("brazo_" + b.split("_")[1]) if b.startswith("arm") else b
            out.add(" ↔ ".join(sorted((norm(b1), norm(b2)))))
        return out

    # Postura de pie: no debe haber ninguna autocolisión.
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.0
    for k, v in zip(Servos(m).names, stand_ctrl()):
        if k in adr:
            d.qpos[adr[k]] = v
    mujoco.mj_forward(m, d)
    print(f"    en la postura de pie: {sorted(pairs()) or 'ninguna ✓'}")
    cnt = Counter()
    N = 3000
    for _ in range(N):
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 1.0
        for k, (lo, hi) in joints.items():
            d.qpos[adr[k]] = rng.uniform(lo, hi)
        mujoco.mj_forward(m, d)
        cnt.update(pairs())
    for p, c in cnt.most_common(12):
        print(f"    {p:<36} {100*c/N:5.1f} % de las posturas")


# ------------------------------------------------------------------ [7]
def test_sensors(m, d, sv):
    print("[7] Sensores vs. estado de la simulación (robot de pie)")
    stand(m, d, sv, 2.0)
    q = d.sensor("imu_quat").data
    dq = abs(abs(np.dot(q, d.xquat[1])) - 1)
    gyro = d.sensor("imu_gyro").data
    acc = d.sensor("imu_acc").data
    R = d.xmat[1].reshape(3, 3)
    print(f"    IMU orientación: diferencia con el torso {dq:.1e} | giróscopo {np.round(gyro, 3)} rad/s (≈0 en reposo)")
    print(f"    acelerómetro {np.round(acc, 2)} m/s²  vs  gravedad en el marco del torso {np.round(R.T @ [0, 0, G], 2)}"
          "  (un acelerómetro en reposo mide +g hacia arriba)")
    jp = max(abs(d.sensor(f"{n}_pos").data[0] - d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]])
             for n in sv.names if not n.endswith("claw"))
    print(f"    encoders: diferencia máx con qpos {jp:.1e} rad | touch: ver [2]")


def main():
    m, d, sv = new()
    test_mass(m, d)
    test_static(m, d, sv)
    test_drop(m, d, sv)
    test_slope(m, d, sv)
    test_servo_step(m, d, sv)
    test_self_collision(m, d)
    test_sensors(m, d, sv)


if __name__ == "__main__":
    main()
