"""¿BatchWalker (PyTorch) hace exactamente lo mismo que ClassicWalker (NumPy)?

El original camina en lazo cerrado en CPU; en cada ciclo se le pasan al de lotes los MISMOS
sensores y se comparan los ángulos objetivo, la velocidad y el feedforward.

Uso: PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.check_gpu_walker perfil|steps|rough|obstacles
"""
import sys

import mujoco
import numpy as np
import torch

from .classic import ClassicWalker
from .eval_gait_switch import profile
from .gait import LEGS, ORDER
from .gpu_walker import BatchWalker
from .model import build_xml, stand_ctrl
from .servo import place_standing
from .terrain import TerrainSpec, generate


def main(case, secs=25.0):
    torch.set_num_threads(2)
    hf = None if case == "perfil" else generate(TerrainSpec(kind=case, seed=1)).hfield
    m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=hf))
    d = mujoco.MjData(m)
    w = ClassicWalker(m, "auto")
    place_standing(m, d)
    w.servos.step(d, stand_ctrl(), 250)
    w.reset(d)
    b = BatchWalker(2, "cpu")                     # 2 copias: también comprueba que no se mezclan
    T = lambda a: torch.tensor(np.stack([a, a]), dtype=torch.float32)
    com = lambda: d.xmat[1].reshape(3, 3).T @ (d.subtree_com[1] - d.xpos[1])
    b.reset(torch.arange(2), T(com()))
    err = {"q": [], "qd": [], "tau_ff": []}
    gaits, first = set(), None
    for k in range(int(secs / 0.01)):
        # El perfil original dura 42 s; se recorre más rápido para ver todos los cambios de marcha.
        c = np.array(profile(k * 0.01 * 42 / secs) if case == "perfil" else (0.10, 0, 0.0))
        args = (T(c), T(w.touch(d)), T(d.xmat[1].reshape(3, 3)), T(com()),
                T(w.servos.state(d)[0][:18].reshape(6, 3)), T(d.qfrc_bias[w.servos.dof[:18]].reshape(6, 3)))
        q = w.control(d, c)
        bq, bqd, bt = b.control(*args)
        for name, x, y in (("q", q, bq), ("qd", w.qd_target, bqd), ("tau_ff", w.tau_ff, bt)):
            err[name].append(np.abs(y.numpy() - x[:18]).max())
        gaits.add(w.gait_key)
        assert ORDER[int(b.gait[0])] == w.gait_key, f"marcha distinta en t={k*0.01:.2f}"
        if first is None and err["q"][-1] > 1e-3:
            first = k * 0.01
        w.servos.step(d, q, 5, tau_ff=w.tau_ff, qd_target=w.qd_target)
    E = {k: np.array(v) for k, v in err.items()}
    print(f"{case:<10} {len(E['q'])} ciclos, marchas {sorted(gaits)}, despegues retenidos {w.lift_delays}, IK recortada {w.ik_clips}"
          f" | error máx q {E['q'].max():.1e} rad, qd {E['qd'].max():.1e} rad/s, tau_ff {E['tau_ff'].max():.1e} N·m"
          f" | ciclos con error > 1e-3 rad: {(E['q'] > 1e-3).sum()}" + (f" (desde t={first:.2f} s)" if first is not None else "  ✓"))


if __name__ == "__main__":
    main(sys.argv[1])
