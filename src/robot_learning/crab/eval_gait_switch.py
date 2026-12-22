"""Evalúa el cambio de marcha automático con un perfil de velocidad variable.

Compara "auto" contra cada marcha fija recorriendo el MISMO perfil: lento -> medio -> rápido ->
medio -> lento, luego lateral rápido y giro. Una marcha fija no puede ser buena en todo: la onda
no llega a velocidades altas (satura) y el trípode es ineficiente a baja velocidad.

Uso:
    uv run python -m robot_learning.crab.eval_gait_switch            # tabla + gráfico
    uv run python -m robot_learning.crab.eval_gait_switch --video    # además, video del modo auto
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .classic import run
from .gait import GAITS

# (inicio en s, comando (vx, vy, wz)). Entre tramos, la rampa del controlador suaviza el cambio.
PROFILE = [(0, (0.03, 0, 0)), (4, (0.10, 0, 0)), (10, (0.25, 0, 0)), (16, (0.10, 0, 0)),
           (22, (0.03, 0, 0)), (27, (0, 0.20, 0)), (33, (0, 0, 0.5)), (38, (0.03, 0, 0))]
DURATION = 42.0


def profile(t):
    c = PROFILE[0][1]
    for t0, cc in PROFILE:
        if t >= t0:
            c = cc
    return c


def _run(args):
    gait, video = args
    return gait, run(gait=gait, cmd=profile, seconds=DURATION, quiet=True,
                     video="runs/clasico_auto_perfil.mp4" if video else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    gaits = ["auto", "wave", "tetrapod", "tripod"]
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(_run, [(g, a.video and g == "auto") for g in gaits]))

    print(f"{'marcha':<10} {'error medio':>11} {'SSM mín':>8} {'SSM medio':>9} {'energía':>8} {'CoT':>5} {'desliz':>6} {'caídas':>6}")
    for g in gaits:
        r = res[g]
        print(f"{r['gait']:<10} {r['err_t']:9.3f} m/s {100*r['ssm_min']:6.1f} cm {100*r['ssm_mean']:7.1f} cm"
              f" {r['energy']:6.0f} J {r['cot_total']:5.2f} {100*r['slip']:5.1f}% {'SÍ' if r['fell'] else 'no':>6}")
    r = res["auto"]
    L = r["log"]
    print("\ncambios de marcha (auto):")
    for t, a_, b in r["switches"]:
        # Margen de estabilidad y velocidad alrededor del cambio (±1.5 s).
        sel = np.abs(L["t"] - t) < 1.5
        print(f"   t={t:5.2f} s  {GAITS[a_].name:>9} → {GAITS[b].name:<9}  SSM mín cerca del cambio {100*L['ssm'][sel].min():5.1f} cm"
              f" | <3 pies cargados {100*np.mean(L['nfeet'][sel] < 3):4.1f} %")

    # Gráfico: velocidad pedida vs lograda, con la marcha activa de fondo.
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    colors = {"wave": "#cfe8cf", "tetrapod": "#fde2b8", "tripod": "#f5c6c6"}
    t = L["t"]
    for i in range(len(t) - 1):
        for a_ in ax:
            a_.axvspan(t[i], t[i + 1], color=colors[L["gait"][i]], lw=0)
    for k, (lab, c, v) in enumerate((("vx [m/s]", "cx", "vx"), ("vy [m/s]", "cy", "vy"), ("wz [rad/s]", "cw", "wz"))):
        ax[k].plot(t, L[c], "k--", lw=1.2, label="pedido")
        for g, col in (("auto", "tab:blue"), ("wave", "tab:green"), ("tripod", "tab:red")):
            sm = np.convolve(res[g]["log"][v], np.ones(25) / 25, mode="same")
            ax[k].plot(res[g]["log"]["t"], sm, color=col, lw=1.4 if g == "auto" else 0.8,
                       alpha=1 if g == "auto" else 0.6, label=f"{res[g]['gait']}")
        ax[k].set_ylabel(lab)
        ax[k].grid(alpha=0.3)
    ax[0].legend(loc="upper left", fontsize=8, ncol=4)
    ax[0].set_title("Cambio de marcha automático — fondo: verde = onda, naranja = tetrápodo, rojo = trípode")
    ax[2].set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig("runs/clasico_auto_perfil.png", dpi=110)
    print("\ngráfico: runs/clasico_auto_perfil.png" + ("  |  video: runs/clasico_auto_perfil.mp4" if a.video else ""))


if __name__ == "__main__":
    main()
