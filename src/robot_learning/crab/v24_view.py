"""Ver en vivo cómo aprende el hexápodo v24: la política más reciente junto a la marcha de referencia.

Los dos reciben la misma orden y el mismo empuje. La física es la de evaluar.py (MuJoCo normal, en CPU, con la
latencia y el ruido del robot real), y la política se recarga sola cada vez que el entrenamiento guarda otra.

  runs/ver_v24.sh v24a        teclas: flechas = orden, E = empujar ya, F = cambiar fuerza, R = reiniciar
"""
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer

sys.path.insert(0, str(Path(__file__).parent / "hexapodo_v24_rl"))
import config as C  # noqa: E402
import evaluar as E  # noqa: E402

SEP = 0.55                                    # m entre los dos robots
ORDENES = [("adelante", (.06, 0., 0.)), ("de lado", (0., .03, 0.)), ("girar", (0., 0., .25)), ("quieto", (0., 0., 0.))]
LADOS = [("adelante", (1, 0)), ("atras", (-1, 0)), ("izquierda", (0, 1)), ("derecha", (0, -1))]
FUERZAS = [20, 30, 35, 40, 45]


def main(name):
    npz = Path("checkpoints/crab") / name / "politica.npz"
    m = E.modelo()
    st = dict(orden=0, f=2, push=0, lado=0, stamp=None, version="esperando la primera", reset=True, caidas=[0, 0], n=0)

    def load():
        """Robots nuevos; si aún no hay política (o se está escribiendo), la de la derecha también es la referencia."""
        path = npz if npz.exists() else None
        try:
            R = [E.Robot(m, path), E.Robot(m)]
        except Exception:                     # archivo a medio escribir: se intenta en la próxima vuelta
            return None
        for r, y in zip(R, (SEP / 2, -SEP / 2)):
            r.d.qpos[1] = y
            mujoco.mj_forward(m, r.d)
        if path:
            st.update(stamp=os.path.getmtime(npz), version=time.strftime("guardada a las %H:%M", time.localtime(os.path.getmtime(npz))))
        return R

    def key(k):
        if k in (265, 263, 262, 264):
            st["orden"] = {265: 0, 263: 1, 262: 2, 264: 3}[k]
        elif k == ord("E"):
            st["push"] = 10
        elif k == ord("F"):
            st["f"] = (st["f"] + 1) % len(FUERZAS)
        elif k == ord("R"):
            st["reset"] = True

    R = load() or [E.Robot(m), E.Robot(m)]
    shown = R[0].d
    down = [0, 0]                             # cuadros que lleva caído cada uno
    with viewer.launch_passive(m, shown, key_callback=key, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.5, 140, -22
        opt = mujoco.MjvOption()
        k = 0
        while v.is_running():
            t0 = time.time()
            new = npz.exists() and os.path.getmtime(npz) != st["stamp"]
            if (new and k % 50 == 0 and time.time() - os.path.getmtime(npz) > 2) or st["reset"] or max(down) > 75:
                N = load()
                if N:
                    if new:
                        st.update(caidas=[0, 0], n=0)
                    R, st["reset"], k, down = N, False, 0, [0, 0]
            if k % 250 == 200:                # un empuje de 0.2 s cada 5 s, rotando la dirección
                st["push"], st["lado"] = 10, st["n"] % 4
                st["n"] += 1
            f = FUERZAS[st["f"]] * np.array(LADOS[st["lado"]][1], float) if st["push"] > 0 else np.zeros(2)
            st["push"] -= st["push"] > 0
            for i, r in enumerate(R):
                if not down[i]:
                    X, _ = r.paso(ORDENES[st["orden"]][1], f)
                    if X[2, 2] < .5 or r.d.qpos[2] < .06:
                        st["caidas"][i] += 1
                        down[i] = 1
                else:
                    down[i] += 1
            k += 1
            with v.lock():
                if R[0].d is not shown:       # el visor dibuja `shown`: se le copia el estado del robot con política
                    shown.qpos[:] = R[0].d.qpos
                    mujoco.mj_forward(m, shown)
                c = (R[0].d.qpos[:3] + R[1].d.qpos[:3]) / 2
                v.cam.lookat[:] = [c[0], c[1], 0.08]
                S = v.user_scn
                S.ngeom = 0
                mujoco.mjv_addGeoms(m, R[1].d, opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, S)
                for i in range(S.ngeom):      # la referencia, en gris
                    S.geoms[i].rgba[:3] = 0.35 + 0.3 * S.geoms[i].rgba[:3].mean()
                if f.any():
                    for r in R:
                        p = r.d.qpos[:3] + [0, 0, 0.12]
                        mujoco.mjv_initGeom(S.geoms[S.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1, .2, .1, 1], np.float32))
                        mujoco.mjv_connector(S.geoms[S.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.012, p - np.append(f, 0) * 0.006, p)
                        S.ngeom += 1
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         "color\ngris\norden\nempuje cada 5 s\ncaidas\nteclas",
                         f"politica ({st['version']})\nmarcha de referencia\n{ORDENES[st['orden']][0]}\n{FUERZAS[st['f']]} N, ultimo hacia {LADOS[st['lado']][0]}\n"
                         f"politica {st['caidas'][0]}, referencia {st['caidas'][1]} (de {st['n']} empujes)\nflechas: orden  E: empujar  F: fuerza  R: reiniciar"))
            v.sync()
            time.sleep(max(0, C.DT - time.time() + t0))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v24a")
