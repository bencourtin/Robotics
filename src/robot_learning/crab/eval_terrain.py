"""Ablación en terreno irregular: se añade una mejora por vez y se mide en todos los terrenos.

  A  clásico ciego         (classic.py, cambio de marcha automático; no usa el mapa)
  B  mapa + apoyo nominal  (TerrainWalker: pies fijos en el mundo, vuelo sobre el perfil del mapa)
  C  + foothold planning   (principio 4)
  D  + pendientes          (principio 5: postura, desplazamiento cuesta arriba, menos patas en el aire)
  E  + free gait           (principio 3, en vez de osciladores de fase)
  F  D + reflejos          (principio 6; reflejo elevador)

Los principios 1 y 2 (estabilidad estática y durante el movimiento) están en todas las variantes
B–F: permiso de despegue con margen actual y predictivo, y gobernador de velocidad.

Uso:
    uv run python -m robot_learning.crab.eval_terrain            # 2 semillas por terreno
    uv run python -m robot_learning.crab.eval_terrain --seeds 4
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .terrain import TerrainSpec
from .terrain_walker import run_course

CONFIGS = {
    "A clásico ciego": dict(controller="classic", gait="auto"),
    "B mapa + nominal": dict(footholds="nominal"),
    "C + footholds": dict(footholds="planned"),
    "D + pendientes": dict(footholds="planned", slope=True),
    "E + free gait": dict(footholds="planned", slope=True, scheduler="free"),
    "F D + reflejos": dict(footholds="planned", slope=True, reflex=True, reflex_slip=False),
}
TERRAINS = {
    "irregular 5 cm": dict(kind="rough", amp=0.05),
    "escalones y zanjas": dict(kind="steps"),
    "rampa 15°": dict(kind="slope", angle=15),
    "rampa 20°": dict(kind="slope", angle=20),
    "lateral 15°": dict(kind="slope_side", angle=15),
    "obstáculos (60 % ocultos)": dict(kind="obstacles", hidden_frac=0.6, n_obstacles=18),
    "mixto": dict(kind="mixed", amp=0.04, angle=15),
}


def _run(job):
    tname, cname, seed = job
    spec = TerrainSpec(seed=seed, **TERRAINS[tname])
    return job, run_course(spec, **CONFIGS[cname])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    jobs = [(t, c, s) for t in TERRAINS for c in CONFIGS for s in range(a.seeds)]
    agg = defaultdict(list)
    with ProcessPoolExecutor(24) as ex:
        for (t, c, s), r in ex.map(_run, jobs):
            agg[(t, c)].append(r)
    print(f"{'terreno':<27} {'variante':<18} {'éxito':>6} {'caídas':>6} {'progreso':>8} {'vel m/s':>7} {'incl máx':>8} {'tibia':>6} {'zanjas':>6} {'CoT':>5}")
    for t in TERRAINS:
        for c in CONFIGS:
            rs = agg[(t, c)]
            n = len(rs)
            cot = [r["cot"] for r in rs if np.isfinite(r["cot"])]
            print(f"{t:<27} {c:<18} {sum(r['reached'] for r in rs):>3}/{n:<2} {sum(r['fell'] for r in rs):>6} "
                  f"{100*np.mean([r['progress'] for r in rs]):7.0f}% {np.mean([r['speed'] for r in rs]):7.3f} "
                  f"{np.mean([r['tilt_max'] for r in rs]):7.1f}° {np.mean([r['shin_hits'] for r in rs]):6.0f} "
                  f"{np.mean([r['forbidden'] for r in rs]):6.1f} {np.mean(cot) if cot else float('nan'):5.2f}")
        print()


if __name__ == "__main__":
    main()
