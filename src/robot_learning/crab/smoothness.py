"""Línea base de SUAVIDAD de la marcha (antes del RL residual).

Corre las variantes A (clásico ciego), D (mejor clásica en terreno) y E (free gait) en varios
terrenos y reporta las métricas de terrain_walker.smoothness_summary.

Uso:
    uv run python -m robot_learning.crab.smoothness --seeds 2
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .eval_terrain import CONFIGS, TERRAINS
from .terrain import TerrainSpec
from .terrain_walker import run_course

VARIANTS = ["A clásico ciego", "D + pendientes", "E + free gait"]
KEYS = [("act_rate", "rad/s"), ("jerk_rms", "m/s³"), ("jerk_p95", "m/s³"), ("ang_rate", "°/s"),
        ("vz", "cm/s"), ("impact", "×peso"), ("slip", "cm/s")]


def _run(job):
    t, c, s = job
    return job, run_course(TerrainSpec(seed=s, **TERRAINS[t]), **CONFIGS[c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="runs/smoothness_baseline.json")
    a = ap.parse_args()
    jobs = [(t, c, s) for t in TERRAINS for c in VARIANTS for s in range(a.seeds)]
    agg = defaultdict(list)
    with ProcessPoolExecutor(24) as ex:
        for (t, c, s), r in ex.map(_run, jobs):
            agg[(t, c)].append(r)
    hdr = f"{'terreno':<27} {'variante':<16} {'éxito':>5} " + " ".join(f"{k}[{u}]".rjust(16) for k, u in KEYS)
    print(hdr)
    out = {}
    for t in TERRAINS:
        for c in VARIANTS:
            rs = agg[(t, c)]
            m = {k: float(np.nanmean([r["smooth"][k] for r in rs])) for k, _ in KEYS}
            out[f"{t} | {c}"] = dict(success=sum(r["reached"] for r in rs) / len(rs), **m)
            print(f"{t:<27} {c:<16} {sum(r['reached'] for r in rs):>2}/{len(rs)} " + " ".join(f"{m[k]:16.2f}" for k, _ in KEYS))
        print()
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"guardado: {a.out}")


if __name__ == "__main__":
    main()
