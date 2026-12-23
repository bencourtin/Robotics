"""Examen de empujes del v24 en MuJoCo normal: igual que evaluar.py, pero el empuje llega en 24 momentos distintos del
paso, con latencia y ruido variables (evaluar.py usa siempre el mismo instante). Solo CPU.

  .venv-v24/bin/python src/robot_learning/crab/v24_push_exam.py [politica.npz ...]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "hexapodo_v24_rl"))
import config as C  # noqa: E402
import evaluar as E  # noqa: E402

DIRS = {"adelante": (1, 0), "atras": (-1, 0), "lateral": (0, 1)}
FUERZAS, REP = (25, 30, 35, 40, 45), 24
_m = None


def caso(a):
    """¿Cae? El empuje de 0.2 s empieza entre 2 y 3.33 s (un ciclo completo de la marcha)."""
    global _m
    npz, d, f, k = a
    _m = _m or E.modelo()
    r = E.Robot(_m, npz, retardo=.01 + .01 * (k % 4), semilla=k)
    t0 = 100 + round(k * 67 / REP)
    for i in range(t0 + 125):
        X, _ = r.paso((.06, 0., 0.), np.array(DIRS[d]) * f if t0 <= i < t0 + 10 else (0., 0.))
        if X[2, 2] < .5 or r.d.qpos[2] < .06:
            return 1
    return 0


if __name__ == "__main__":
    P = [None] + sys.argv[1:]
    J = [(p, d, f, k) for p in P for d in DIRS for f in FUERZAS for k in range(REP)]
    with ProcessPoolExecutor(12) as ex:
        R = np.array(list(ex.map(caso, J, chunksize=12))).reshape(len(P), len(DIRS), len(FUERZAS), REP).mean(-1) * 100
    print(f"{'% de caídas':34}" + "".join(f"{d + ' ' + str(f):>13}" for d in DIRS for f in FUERZAS))
    for p, r in zip(P, R):
        print(f"{(p or 'referencia')[-34:]:34}" + "".join(f"{x:12.0f}%" for x in r.ravel()))
