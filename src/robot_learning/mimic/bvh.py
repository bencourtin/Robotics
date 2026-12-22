"""Parser mínimo de BVH + cinemática directa (FK).

Un BVH guarda un esqueleto (jerarquía de huesos con offsets) y, por frame, los
valores de cada canal (rotaciones Euler y, en la raíz, una traslación).
Aquí solo necesitamos las POSICIONES 3D de las articulaciones por frame, que es
lo que usa el retargeting.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class BVH:
    names: list[str]
    parents: list[int]            # -1 para la raíz
    offsets: np.ndarray           # (J, 3) offset del hueso respecto al padre (unidades del archivo)
    channels: list[list[str]]     # canales de cada articulación, en orden de archivo
    frame_time: float
    data: np.ndarray              # (T, total_canales)

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time


def parse(path: str) -> BVH:
    with open(path) as f:
        tokens = f.read().split()
    i = 0
    names, parents, offsets, channels = [], [], [], []
    stack: list[int] = []  # pila de índices de padres
    assert tokens[i] == "HIERARCHY"
    i += 1
    pending = None  # índice de la articulación cuyo bloque '{' acabamos de abrir
    while tokens[i] != "MOTION":
        t = tokens[i]
        if t in ("ROOT", "JOINT"):
            names.append(tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3))
            channels.append([])
            pending = len(names) - 1
            i += 2
        elif t == "End":      # "End Site": hoja sin canales; saltamos su bloque
            depth, i = 0, i + 2
            while True:
                if tokens[i] == "{":
                    depth += 1
                elif tokens[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        elif t == "{":
            stack.append(pending)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets[stack[-1]] = np.array(tokens[i + 1:i + 4], float)
            i += 4
        elif t == "CHANNELS":
            n = int(tokens[i + 1])
            channels[stack[-1]] = tokens[i + 2:i + 2 + n]
            i += 2 + n
        else:
            raise ValueError(f"token inesperado en BVH: {t}")
    i += 1  # MOTION
    assert tokens[i] == "Frames:"
    n_frames = int(tokens[i + 1])
    assert tokens[i + 2] == "Frame" and tokens[i + 3] == "Time:"
    frame_time = float(tokens[i + 4])
    data = np.array(tokens[i + 5:], float).reshape(n_frames, -1)
    return BVH(names, parents, np.array(offsets), channels, frame_time, data)


def _axis_rot(axis: str, deg: np.ndarray) -> np.ndarray:
    """Matrices de rotación (T,3,3) alrededor de un eje, ángulos en grados."""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "Y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.stack([np.stack(r, -1) for r in m], -2)


def forward_kinematics(bvh: BVH) -> np.ndarray:
    """Posiciones mundiales (T, J, 3) de cada articulación, en unidades del archivo.

    Se ignora el OFFSET de la raíz y se usa su traslación por frame (así lo hace
    también el código oficial de LAFAN1).
    """
    T, J = bvh.data.shape[0], len(bvh.names)
    col, pos, rot = 0, np.zeros((T, J, 3)), np.zeros((T, J, 3, 3))
    for j in range(J):
        trans = np.zeros((T, 3))
        local = np.tile(np.eye(3), (T, 1, 1))
        for ch in bvh.channels[j]:
            v = bvh.data[:, col]
            col += 1
            if ch.endswith("position"):
                trans[:, "XYZ".index(ch[0])] = v
            else:
                # El orden de los canales = orden de multiplicación de matrices.
                local = local @ _axis_rot(ch[0], v)
        p = bvh.parents[j]
        if p < 0:
            pos[:, j], rot[:, j] = trans, local
        else:
            pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", rot[:, p], bvh.offsets[j])
            rot[:, j] = rot[:, p] @ local
    return pos
