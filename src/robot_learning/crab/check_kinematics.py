"""Valida la FK/IK de patas y garras y comprueba que alcanzan sus posiciones objetivo.

Pruebas:
  1. FK analítica vs. MuJoCo (cuerpo rígido, configuraciones aleatorias).
  2. Ida y vuelta IK -> FK (¿la IK llega al punto pedido?).
  3. Alcance de las patas: caja de pasos que necesitará la marcha alrededor de la postura de pie.
  4. Alcance de las garras: agarrar en el suelo delante del robot y llevar a la cámara.
  5. Prueba dinámica: con PD, gravedad y límites de torque, ¿llegan de verdad a los objetivos?
  6. Gráfico de espacios de trabajo en runs/crab_workspace.png.

Uso:
    uv run python -m robot_learning.crab.check_kinematics
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from . import kinematics as K
from .model import ARM_LIMITS, LEG_LIMITS, STAND, build_xml, stand_ctrl
from .servo import Servos, place_standing

rng = np.random.default_rng(0)
FOOT_R = 0.022           # radio del pie: el centro queda a esta altura sobre el suelo
STAND_H = 0.205          # altura del torso de pie (medida en check.py)


def rand_q(limits, keys):
    return np.array([rng.uniform(*limits[k]) for k in keys])


def jadr(m, name):
    return m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]


def to_torso(d, p_world):
    R = d.xmat[1].reshape(3, 3)
    return R.T @ (p_world - d.xpos[1])


def mj_tcp(m, d, arm):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_hand")
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([K.TCP_X, 0, 0])


def test_fk_vs_mujoco(m, d):
    leg_keys, arm_keys = ("hip", "knee1", "knee2"), ("yaw", "pitch", "elbow", "wrist")
    err_leg = err_arm = 0.0
    for _ in range(500):
        mujoco.mj_resetData(m, d)
        qs = {n: rand_q(LEG_LIMITS, leg_keys) for n in K.LEG_NAMES}
        qa = {a: rand_q(ARM_LIMITS, arm_keys) for a in ("armL", "armR")}
        for n, q in qs.items():
            for k, v in zip(leg_keys, q):
                d.qpos[jadr(m, f"{n}_{k}")] = v
        for a, q in qa.items():
            for k, v in zip(arm_keys, q):
                d.qpos[jadr(m, f"{a}_{k}")] = v
        mujoco.mj_kinematics(m, d)
        for n, q in qs.items():
            p_mj = to_torso(d, d.geom(f"{n}_foot").xpos)
            err_leg = max(err_leg, np.linalg.norm(p_mj - K.leg_fk(n, q)))
        for a, q in qa.items():
            err_arm = max(err_arm, np.linalg.norm(to_torso(d, mj_tcp(m, d, a)) - K.arm_fk(a, q)[0]))
    print(f"[1] FK vs MuJoCo (500 config. aleatorias): error máx pata {err_leg:.1e} m, garra {err_arm:.1e} m")


def test_roundtrip():
    e_leg, e_arm, n_leg, n_arm = 0.0, 0.0, 0, 0
    for _ in range(2000):
        n = K.LEG_NAMES[rng.integers(6)]
        q = rand_q(LEG_LIMITS, ("hip", "knee1", "knee2"))
        p = K.leg_fk(n, q)
        res = K.leg_ik(n, p)
        if res.reachable:
            e_leg = max(e_leg, np.linalg.norm(K.leg_fk(n, res.q) - p)); n_leg += 1
        a = ("armL", "armR")[rng.integers(2)]
        q = rand_q(ARM_LIMITS, ("yaw", "pitch", "elbow", "wrist"))
        p, phi = K.arm_fk(a, q)
        res = K.arm_ik(a, p, phi)
        if res.reachable:
            e_arm = max(e_arm, np.linalg.norm(K.arm_fk(a, res.q)[0] - p)); n_arm += 1
    print(f"[2] Ida y vuelta IK->FK: pata {n_leg}/2000 error máx {e_leg:.1e} m | garra {n_arm}/2000 error máx {e_arm:.1e} m")


def stance_foot(n):
    return K.leg_fk(n, STAND)


def test_leg_reach():
    """Trayectorias de paso reales: línea de apoyo en el suelo + arco de vuelo.

    Para cada dirección de marcha (16 direcciones, incluye adelante, lateral y diagonal) el pie
    recorre un paso de longitud S centrado en su posición de pie. En vuelo sigue un arco
    parabólico que llega a la altura LIFT en el centro del paso (no en los extremos).
    """
    print("[3] Alcance de patas en trayectorias de paso (16 direcciones):")
    s = np.linspace(-1, 1, 21)
    for step, lift in ((0.08, 0.04), (0.10, 0.05), (0.12, 0.06), (0.16, 0.06)):
        bad = {}
        for n in K.LEG_NAMES:
            p0 = stance_foot(n)
            for th in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                u = np.array([np.cos(th), np.sin(th), 0.0])
                for arc in (0.0, 1.0):          # 0 = apoyo (en el suelo), 1 = vuelo (arco)
                    for si in s:
                        p = p0 + si * step / 2 * u + [0, 0, arc * lift * (1 - si * si)]
                        if not K.leg_ik(n, p).ok:
                            bad.setdefault(n, set()).add(round(np.degrees(th)))
        n_bad = sum(len(v) for v in bad.values())
        msg = f"    paso {step*100:.0f} cm, levantar {lift*100:.0f} cm: {96 - n_bad}/96 (pata×dirección) completas"
        if bad:
            msg += "  · fallan: " + "; ".join(f"{k}: {sorted(v)}°" for k, v in sorted(bad.items()))
        print(msg)


def test_foot_clearance():
    """Distancia mínima entre pies vecinos (mismo lado) durante un paso de trípode.

    En trípode, dos patas vecinas van en contrafase: cuando una avanza, la otra retrocede.
    El peor caso es cuando quedan en extremos opuestos del paso. Umbral: diámetro del pie
    (4.4 cm) + 1 cm de margen.
    """
    print("[3b] Distancia entre pies vecinos en trípode (peor dirección):")
    pairs = [(f"{s}0", f"{s}1") for s in "LR"] + [(f"{s}1", f"{s}2") for s in "LR"]
    for step in (0.06, 0.08, 0.10, 0.12, 0.16):
        dmin = np.inf
        for a, b in pairs:
            pa, pb = stance_foot(a), stance_foot(b)
            for th in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                u = np.array([np.cos(th), np.sin(th), 0.0])
                for si in np.linspace(-1, 1, 21):
                    dmin = min(dmin, np.linalg.norm((pa + si * step / 2 * u) - (pb - si * step / 2 * u)))
        print(f"    paso {step*100:.0f} cm: distancia mínima {dmin*100:.1f} cm  {'✓' if dmin > 0.054 else '✗ chocan'}")


def arm_targets():
    """Objetivos de la garra en el marco del torso (torso a STAND_H sobre el suelo)."""
    # Punto de agarre a 5 cm del suelo: con la garra vertical, las puntas de las mandíbulas
    # (3.5 cm más abajo) quedan a 1.5 cm del suelo. Con 2.5 cm se clavaban; con 4 cm aún rozaban al abrir.
    ground = -STAND_H + 0.05
    targets = {}
    for x, y in itertools.product((0.30, 0.35, 0.40, 0.45), (-0.10, 0.0, 0.10)):
        targets[f"suelo x={x:.2f} y={y:+.2f}"] = np.array([x, y, ground])
    targets["frente a la cámara"] = np.array([0.30, 0.0, 0.0])
    targets["altura del torso, abierto"] = np.array([0.30, 0.20, 0.0])
    targets["arriba"] = np.array([0.25, 0.08, 0.15])
    return targets


def test_arm_reach():
    print("[4] Alcance de garras (garra preferentemente vertical para agarrar desde arriba):")
    for name, p in arm_targets().items():
        cells = []
        for a in ("armL", "armR"):
            res, phi = K.arm_ik_any(a, p)
            cells.append(f"{a}: {'✓' if res.ok else '✗'} ataque {np.degrees(phi):4.0f}°" if res.ok
                         else f"{a}: ✗ {'alcance' if not res.reachable else 'límites'}")
        print(f"    {name:<28} {' | '.join(cells)}")


def test_dynamic(m, d):
    """Con el robot de pie: una pata levantada a varios objetivos y cada garra a sus objetivos.

    Usa el modelo de servo (PD a 500 Hz + curva torque-velocidad), fricción e inercia de rotor.
    """
    print("[5] Prueba dinámica (servos + gravedad + fricción, robot apoyado en el suelo):")
    servos = Servos(m)
    base = stand_ctrl()
    act = {n: i for i, n in enumerate(servos.names)}

    place_standing(m, d)
    servos.step(d, base, int(1.0 / m.opt.timestep))
    # Pata delantera izquierda: levantar y moverla (el robot queda sobre 5 patas).
    errs = []
    for dp in ([0, 0, 0.05], [0.05, 0, 0.05], [-0.05, 0, 0.05], [0, 0.04, 0.06]):
        target = stance_foot("L0") + np.array(dp)
        res = K.leg_ik("L0", target)
        tgt = base.copy()
        tgt[[act[f"L0_{k}"] for k in ("hip", "knee1", "knee2")]] = res.q
        servos.step(d, tgt, int(1.5 / m.opt.timestep))
        # El objetivo es relativo al torso: comparamos en el marco del torso (que pudo inclinarse).
        errs.append(np.linalg.norm(to_torso(d, d.geom("L0_foot").xpos) - target))
    print(f"    pata L0 levantada (4 objetivos): error medio {np.mean(errs)*100:.1f} cm, máx {np.max(errs)*100:.1f} cm")
    for gc in (False, True):
        servos.step(d, base, int(1.0 / m.opt.timestep))
        print(f"    -- brazos {'CON' if gc else 'SIN'} compensación de gravedad --")
        for a in ("armL", "armR"):
            errs, fails = [], []
            arm_ids = np.array([act[f"{a}_{k}"] for k in ("yaw", "pitch", "elbow", "wrist")])
            mask = np.zeros(m.nu, bool); mask[arm_ids] = True
            for name, p in arm_targets().items():
                res, phi = K.arm_ik_any(a, p)
                if not res.ok:
                    continue
                # Volver a la postura de reposo entre objetivos: ir directo de un punto junto al
                # suelo a otro arrastra la mandíbula de goma por el suelo y se traba (realista:
                # una rutina de agarre siempre levanta la garra entre puntos).
                servos.step(d, base, int(0.75 / m.opt.timestep))
                tgt = base.copy()
                tgt[arm_ids] = res.q
                for _ in range(int(1.5 / m.opt.timestep)):
                    # La compensación se recalcula en cada paso (depende de la postura actual).
                    servos.apply(d, tgt, servos.gravity_ff(d, mask) if gc else None)
                    mujoco.mj_step(m, d)
                e = np.linalg.norm(to_torso(d, mj_tcp(m, d, a)) - p)
                errs.append(e)
                if e > 0.02:
                    fails.append(f"{name} ({e*100:.1f} cm)")
            print(f"    {a}: {len(errs)} objetivos, error medio {np.mean(errs)*100:.1f} cm, máx {np.max(errs)*100:.1f} cm"
                  + (f"  · >2 cm: {', '.join(fails)}" if fails else ""))


def plot_workspace():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    # Muestreo del espacio articular -> nube de puntos alcanzables.
    for n in K.LEG_NAMES:
        P = np.array([K.leg_fk(n, rand_q(LEG_LIMITS, ("hip", "knee1", "knee2"))) for _ in range(3000)])
        axs[0].scatter(P[:, 0], P[:, 1], s=0.5, alpha=0.15, color="tab:blue" if n[0] == "L" else "tab:green")
        s = stance_foot(n)
        axs[0].add_patch(plt.Rectangle((s[0] - 0.06, s[1] - 0.06), 0.12, 0.12, fill=False, color="k", lw=0.8))
        axs[0].plot(*s[:2], "k.")
    for a, col in (("armL", "tab:orange"), ("armR", "tab:red")):
        P = np.array([K.arm_fk(a, rand_q(ARM_LIMITS, ("yaw", "pitch", "elbow", "wrist")))[0] for _ in range(6000)])
        axs[0].scatter(P[:, 0], P[:, 1], s=0.5, alpha=0.1, color=col)
        sel = np.abs(P[:, 1] - np.sign(K.arm_base(a)[1]) * 0.09) < 0.02   # corte vertical cerca del eje del brazo
        axs[1].scatter(P[sel, 0], P[sel, 2], s=1, alpha=0.3, color=col, label=f"{a} (corte en y≈±0.09)")
    P = np.array([K.leg_fk("L1", rand_q(LEG_LIMITS, ("hip", "knee1", "knee2"))) for _ in range(6000)])
    sel = np.abs(P[:, 0]) < 0.015
    axs[1].scatter(P[sel, 1], P[sel, 2], s=1, alpha=0.3, color="tab:blue", label="pata L1 (corte en x≈0, eje = y)")
    T = np.array([p for p in arm_targets().values()])
    for ax, (i, j) in zip(axs, ((0, 1), (0, 2))):
        ax.plot(T[:, i], T[:, j], "kx", ms=7, label="objetivos de garra")
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
    axs[1].axhline(-STAND_H, color="saddlebrown", lw=2, label="suelo")
    axs[0].set(title="Vista superior: espacio de trabajo (patas azul/verde, garras)\ncuadros = caja de paso ±6 cm",
               xlabel="x [m] (frente)", ylabel="y [m] (izquierda)")
    axs[1].set(title="Vista lateral", xlabel="x o y [m]", ylabel="z [m]")
    axs[1].legend(fontsize=7, loc="upper left")
    out = "runs/crab_workspace.png"
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print(f"[6] gráfico: {out}")


def main():
    m = mujoco.MjModel.from_xml_string(build_xml(with_object=False))
    d = mujoco.MjData(m)
    test_fk_vs_mujoco(m, d)
    test_roundtrip()
    test_leg_reach()
    test_foot_clearance()
    test_arm_reach()
    test_dynamic(m, d)
    plot_workspace()


if __name__ == "__main__":
    main()
