"""Retargeting BVH -> humanoide de MuJoCo por IK de keypoints.

Idea: en vez de convertir ángulos Euler (los ejes del humanoide de MuJoCo son
diagonales y no coinciden con los del BVH), comparamos POSICIONES. Para cada
frame buscamos el `qpos` del humanoide tal que sus articulaciones (cadera,
rodilla, tobillo, hombro, codo, mano, cabeza) caigan donde estaban las del actor.
Se resuelve con mínimos cuadrados amortiguados (Gauss-Newton) usando el
jacobiano de MuJoCo, arrancando del frame anterior (continuidad temporal).

Uso:
    uv run python -m robot_learning.mimic.retarget \
        --bvh data/mocap/lafan1/walk1_subject1.bvh --start 0 --end 20 \
        --out data/mocap/clips/walk1.npz
"""

import argparse

import mujoco
import numpy as np
from tqdm import tqdm

from ..imitation.expert import make_env
from .bvh import forward_kinematics, parse
from .motion import Motion

# (nombre BVH, tipo en MuJoCo, nombre en MuJoCo, peso)
KEYPOINTS = [
    ("Hips",          "body", "pelvis",          3.0),
    ("RightUpLeg",    "body", "right_thigh",     1.0),
    ("RightLeg",      "body", "right_shin",      1.0),
    ("RightFoot",     "body", "right_foot",      1.5),
    ("LeftUpLeg",     "body", "left_thigh",      1.0),
    ("LeftLeg",       "body", "left_shin",       1.0),
    ("LeftFoot",      "body", "left_foot",       1.5),
    ("RightArm",      "body", "right_upper_arm", 1.0),
    ("RightForeArm",  "body", "right_lower_arm", 1.0),
    ("RightHand",     "geom", "right_hand",      1.0),
    ("LeftArm",       "body", "left_upper_arm",  1.0),
    ("LeftForeArm",   "body", "left_lower_arm",  1.0),
    ("LeftHand",      "geom", "left_hand",       1.0),
    ("Head",          "geom", "head",            0.3),
]


def to_mujoco_frame(pos: np.ndarray, names: list[str], unit: float) -> np.ndarray:
    """BVH (Y arriba) -> MuJoCo (Z arriba), alineado para mirar hacia +X.

    El mapeo (x,y,z)->(x,-z,y) es una rotación propia (det=+1). Luego giramos
    alrededor de Z para que, en el primer frame, el actor mire a +X (como el
    humanoide de MuJoCo) y trasladamos la pelvis inicial a x=y=0.
    """
    p = pos * unit
    p = np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)
    hips = p[:, names.index("Hips")]
    left = p[0, names.index("LeftUpLeg")] - p[0, names.index("RightUpLeg")]
    fwd = np.cross(left, [0, 0, 1.0])            # (f, l, u) es un triedro directo: f = l x u
    yaw = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p = (p - np.array([hips[0, 0], hips[0, 1], 0.0])) @ R.T
    return p


def foot_clearance(model: mujoco.MjModel) -> float:
    """Altura del tobillo sobre el suelo cuando la planta toca el suelo."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    g = model.geom("right_foot").id
    axis_z = abs(d.geom_xmat[g].reshape(3, 3)[2, 2])
    lowest = d.geom_xpos[g][2] - axis_z * model.geom_size[g][1] - model.geom_size[g][0]
    return float(d.xpos[model.body("right_foot").id][2] - lowest)


def retarget(bvh_path: str, start_s: float, end_s: float | None, unit: float = 0.01,
             iters: int = 25, damping: float = 1e-3, reg: float = 5e-3):
    bvh = parse(bvh_path)
    f0 = int(start_s * bvh.fps)
    f1 = len(bvh.data) if end_s is None else min(len(bvh.data), int(end_s * bvh.fps))
    pos = to_mujoco_frame(forward_kinematics(bvh), bvh.names, unit)[f0:f1]

    model = make_env().unwrapped.model
    data = mujoco.MjData(model)
    idx = {n: i for i, n in enumerate(bvh.names)}
    targets = np.stack([pos[:, idx[k[0]]] for k in KEYPOINTS], 1)  # (T, K, 3)
    w = np.repeat([k[3] for k in KEYPOINTS], 3)

    # Escala: cociente de longitudes de pierna (cadera->tobillo) humanoide / actor.
    mujoco.mj_forward(model, data)
    leg_model = np.linalg.norm(data.xpos[model.body("right_foot").id] - data.xpos[model.body("right_thigh").id])
    leg_actor = np.linalg.norm(pos[0, idx["RightFoot"]] - pos[0, idx["RightUpLeg"]])
    scale = leg_model / leg_actor
    targets = targets * scale

    # Suelo: el percentil 1 de la altura del tobillo (en el actor) debe coincidir
    # con la altura del tobillo del humanoide con el pie apoyado.
    ankle_z = np.minimum(targets[:, 3, 2], targets[:, 6, 2])
    targets[..., 2] += foot_clearance(model) - np.percentile(ankle_z, 1)

    ids = [(model.body(k[2]).id if k[1] == "body" else model.geom(k[2]).id) for k in KEYPOINTS]
    is_body = [k[1] == "body" for k in KEYPOINTS]
    nv, K = model.nv, len(KEYPOINTS)
    jr = model.jnt_range[1:]  # límites de las articulaciones (sin la raíz libre)

    q = model.qpos0.copy()
    q[:3] = targets[0, 0]
    out, errs = [], []
    for t in tqdm(range(len(targets)), desc="IK"):
        data.qpos[:] = q
        q_prev = q.copy()
        for _ in range(200 if t == 0 else iters):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            J, err = np.zeros((3 * K, nv)), np.zeros(3 * K)
            for k in range(K):
                jp = np.zeros((3, nv))
                if is_body[k]:
                    mujoco.mj_jacBody(model, data, jp, None, ids[k])
                    cur = data.xpos[ids[k]]
                else:
                    mujoco.mj_jacGeom(model, data, jp, None, ids[k])
                    cur = data.geom_xpos[ids[k]]
                J[3 * k:3 * k + 3] = jp
                err[3 * k:3 * k + 3] = targets[t, k] - cur
            H = J.T @ (w[:, None] * J) + damping * np.eye(nv)
            g = J.T @ (w * err)
            # Regularización suave hacia el frame anterior en los ángulos (evita saltos).
            H[6:, 6:] += reg * np.eye(nv - 6)
            g[6:] += reg * (q_prev[7:] - data.qpos[7:])
            dq = np.linalg.solve(H, g)
            mujoco.mj_integratePos(model, data.qpos, dq, 1.0)
            data.qpos[7:] = np.clip(data.qpos[7:], jr[:, 0], jr[:, 1])
            if np.abs(dq).max() < 1e-5:
                break
        q = data.qpos.copy()
        out.append(q)
        errs.append(np.linalg.norm(err.reshape(K, 3), axis=1))
    return Motion(np.array(out), bvh.fps), np.array(errs), [k[2] for k in KEYPOINTS], scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="segundo inicial")
    ap.add_argument("--end", type=float, default=None, help="segundo final")
    ap.add_argument("--unit", type=float, default=0.01, help="unidades BVH -> metros (LAFAN1: cm)")
    args = ap.parse_args()

    motion, errs, names, scale = retarget(args.bvh, args.start, args.end, args.unit)
    motion.save(args.out)
    print(f"{args.out}: {len(motion.qpos)} frames a {motion.fps:.0f} fps ({motion.duration:.1f} s), escala {scale:.3f}")
    print("Error medio de IK por keypoint (cm):")
    for n, e in zip(names, errs.mean(0) * 100):
        print(f"  {n:16s} {e:5.1f}")


if __name__ == "__main__":
    main()
