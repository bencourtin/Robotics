"""Evaluación comparativa de las marchas clásicas (trípode, tetrápodo, onda).

Para cada marcha prueba comandos al 80 % de su velocidad máxima (adelante, atrás, lateral,
diagonal, giro) y uno común lento (0.05 m/s) para comparar a igual velocidad. En suelo plano y
en terreno irregular (baldosas de hasta 3 cm) con y sin control de contacto.
Corre en paralelo (un proceso por simulación).

Uso:
    uv run python -m robot_learning.crab.eval_classic
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .classic import run
from .gait import GAITS

R_FEET = 0.33  # m: distancia típica de los pies al centro (para convertir velocidad en giro)


def jobs():
    out = []
    for g, spec in GAITS.items():
        v = 0.8 * spec.max_speed
        cmds = {"adelante lento": (0.05, 0, 0), "adelante 80%": (v, 0, 0), "atrás 80%": (-v, 0, 0),
                "lateral 80%": (0, v, 0), "diagonal 80%": (v / np.sqrt(2), v / np.sqrt(2), 0),
                "giro 80%": (0, 0, v / R_FEET)}
        for name, c in cmds.items():
            out.append(dict(key=(g, "plano", name), kw=dict(gait=g, cmd=c, seconds=12)))
        for adapt in (True, False):
            out.append(dict(key=(g, f"irregular {'con' if adapt else 'SIN'} contacto", "adelante lento"),
                            kw=dict(gait=g, cmd=(0.05, 0, 0), seconds=20, terrain_h=0.03, adapt=adapt, level=adapt)))
    return out


def _run(job):
    return job["key"], run(quiet=True, **job["kw"])


def main():
    J = jobs()
    with ProcessPoolExecutor(max_workers=min(len(J), 20)) as ex:
        res = dict(ex.map(_run, J))
    print(f"{'marcha':<10} {'suelo':<24} {'comando':<15} {'pedido (vx vy wz)':>20} {'logrado':>20} {'seguim.':>7} "
          f"{'SSM mín/medio cm':>16} {'<3 pies':>7} {'CoT':>5} {'desliz':>6} {'incl°':>5}")
    for g in GAITS:
        print(f"-- {GAITS[g].name}: β={GAITS[g].beta:.2f}, periodo {GAITS[g].period:.1f} s, vel. máx {GAITS[g].max_speed:.2f} m/s")
        for (gg, ground, name), r in res.items():
            if gg != g:
                continue
            ref = np.linalg.norm(r["cmd"][:2]) + R_FEET * abs(r["cmd"][2])
            track = 100 * (1 - r["err"] / ref) if ref > 0 else np.nan
            if ref > 0 and abs(r["cmd"][2]) > 0:
                track = 100 * (1 - abs(r["v"][2] - r["cmd"][2]) / abs(r["cmd"][2]))
            print(f"{r['gait']:<10} {ground:<24} {name:<15} {np.array2string(r['cmd'], precision=3):>20} "
                  f"{np.array2string(r['v'], precision=3):>20} {track:6.0f}% "
                  f"{100*r['ssm_min']:7.1f}/{100*r['ssm_mean']:<7.1f} {100*r['few_feet']:6.1f}% {r['cot']:5.2f} "
                  f"{100*r['slip']:5.1f}% {r['tilt']:5.1f}{'  CAYÓ' if r['fell'] else ''}")


if __name__ == "__main__":
    main()
