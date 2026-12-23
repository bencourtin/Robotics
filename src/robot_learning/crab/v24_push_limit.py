"""¿Qué empujes puede resistir el cuerpo del v24? Cota superior, sin aprendizaje.

Para cada empuje se busca (método de entropía cruzada, CEM) la mejor secuencia de correcciones sobre la marcha de
referencia, con todo a favor: simulación sin ruido, empuje conocido y muchos intentos. La reacción empieza 40 ms
después del empuje y pasa por la latencia normal (20 ms). Si ni así se salva, ninguna política podrá; si se salva,
es posible, aunque una política real (que no conoce el empuje) quede por debajo.

  PYTHONPATH=src .venv-v24/bin/python -m robot_learning.crab.v24_push_limit --rango politica|total
"""
import argparse
import json
import time

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

from .v24_env import C, Hexapodo, K

ORDEN = jp.array([.06, 0., 0.])
T, N_KNOT, EACH = 90, 9, 5                    # 1.8 s; 9 nudos cada 0.1 s y después vuelve a la referencia
DIRS = {"adelante": (1, 0), "atras": (-1, 0), "lateral": (0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rango", default="politica", choices=["politica", "total"])
    ap.add_argument("--fuerzas", default="35,40,45")
    ap.add_argument("--dirs", default="adelante,atras,lateral")
    ap.add_argument("--pob", type=int, default=256)
    ap.add_argument("--iters", type=int, default=15)
    a = ap.parse_args()
    dirs = a.dirs.split(",")
    env = Hexapodo(azar=False, empujes=False)
    m, tor, sub = env.mx, env.torso, env.sub
    # politica: lo que permite ESCALA. total: todo el recorrido de los servos (siempre recortado a los límites del CAD).
    esc = jp.array(C.ESCALA if a.rango == "politica" else np.tile([.63, 1.75, .91], 6))

    def paso(s, act, f):
        d, fase, amp, prev = s
        fase, amp = K.avanzar_fase(jp, fase, amp, ORDEN)
        new = jp.clip(K.referencia(jp, fase, amp, ORDEN) + esc * act, K.BAJO, K.ALTO)
        d = d.replace(ctrl=prev, xfrc_applied=d.xfrc_applied.at[tor, :2].set(f))      # 20 ms de latencia
        d = jax.lax.fori_loop(0, sub, lambda _, x: mjx.step(m, x), d)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        bad = (up < .5) | (d.qpos[2] < .06) | jp.any(jp.isnan(d.qpos))
        return (d, fase, amp, new), (up, bad)

    d = mjx.make_data(env.m, impl="jax").replace(qpos=env.q0, ctrl=jp.array(K.BASE))
    s = (mjx.forward(m, d), jp.zeros(()), jp.zeros(()), jp.array(K.BASE))
    ciclo = round(2 * C.PASO / .06 / C.DT)
    walk = jax.jit(lambda s, n: jax.lax.fori_loop(0, n, lambda _, x: paso(x, jp.zeros(18), jp.zeros(2))[0], s))
    starts = []
    s = walk(s, 200)
    for _ in range(4):                        # el empuje llega en 4 momentos distintos del paso
        starts.append(s)
        s = walk(s, ciclo // 4)
    casos = [(n, f, i) for n in dirs for f in map(float, a.fuerzas.split(",")) for i in range(4)]
    S = jax.tree.map(lambda *x: jp.stack(x), *[starts[c[2]] for c in casos])
    Fz = jp.array([np.array(DIRS[c[0]]) * c[1] for c in casos], dtype=jp.float32)

    def rollout(s, f, knots):
        def g(s, t):
            u = (t - 2) / EACH
            i = jp.clip(jp.floor(u).astype(int), 0, N_KNOT - 1)
            pad = jp.concatenate([knots, jp.zeros((1, 18))])
            act = jp.where((t < 2) | (u >= N_KNOT), 0., pad[i] + (u - i) * (pad[i + 1] - pad[i]))
            return paso(s, jp.clip(act, -1., 1.), jp.where(t < 10, f, 0.))
        _, (up, bad) = jax.lax.scan(g, s, jp.arange(T))
        dead = jp.cumsum(bad) > 0
        up = jp.nan_to_num(up, nan=-1.)
        cost = dead.sum() / T * 10 + (1 - jp.where(dead, -1., up)).mean() * 3 + (1 - up[-15:].min()) * 3 + .02 * (knots ** 2).mean()
        ok = ~dead[-1] & (up[-15:].min() > .97)                       # de pie y nivelado (<14°) al final
        return cost, ok, jp.degrees(jp.arccos(jp.clip(up.min(), -1, 1)))

    many = jax.jit(jax.vmap(jax.vmap(rollout, (None, None, 0))))
    nc = len(casos)
    _, ref, _ = many(S, Fz, jp.zeros((nc, 1, N_KNOT, 18)))
    ref = np.array(ref)[:, 0]
    mu, sd, key = jp.zeros((nc, N_KNOT, 18)), jp.full((nc, N_KNOT, 18), .5), jax.random.PRNGKey(0)
    best = np.full(nc, 1e9)
    Kb = np.zeros((nc, N_KNOT, 18))
    ok_best, inc, hist, t0 = np.zeros(nc, bool), np.zeros(nc), [], time.time()
    for it in range(a.iters):
        key, k = jax.random.split(key)
        X = jp.clip(mu[:, None] + sd[:, None] * jax.random.normal(k, (nc, a.pob, N_KNOT, 18)), -1, 1).at[:, 0].set(mu)
        c, ok, tl = many(S, Fz, X)
        i = np.array(c.argmin(1))
        cb = np.array(c)[np.arange(nc), i]
        w = cb < best
        best = np.where(w, cb, best)
        ok_best = np.where(w, np.array(ok)[np.arange(nc), i], ok_best)
        Kb[w] = np.array(X[jp.arange(nc), i])[w]
        inc = np.where(w, np.array(tl)[np.arange(nc), i], inc)
        el = jp.take_along_axis(X, jp.argsort(c, 1)[:, :a.pob // 10, None, None], 1)
        mu, sd = .2 * mu + .8 * el.mean(1), jp.maximum(.2 * sd + .8 * el.std(1), .05)
        hist.append(int(ok_best.sum()))
        print(f"  vuelta {it + 1}/{a.iters}: {hist[-1]}/{nc} salvados, {time.time() - t0:.0f} s", flush=True)
    print(f"rango {a.rango}: {time.time()-t0:.0f} s, casos salvados por iteración {hist}")
    out = []
    for n in dirs:
        for f in map(float, a.fuerzas.split(",")):
            j = [q for q, c in enumerate(casos) if c[0] == n and c[1] == f]
            out.append(dict(dir=n, N=f, referencia=int(ref[j].sum()), mejor=int(ok_best[j].sum()), inclinacion=[round(float(x)) for x in inc[j]]))
            print(f"  {n:9} {f:3.0f} N: se salva la referencia {ref[j].sum()}/4 | mejor reacción {ok_best[j].sum()}/4 | inclinación máx {out[-1]['inclinacion']}", flush=True)
    np.savez(f"runs/crab_gpu/v24_empuje_{a.rango}.npz", nudos=Kb, esc=np.array(esc), casos=np.array([(list(DIRS).index(n), f, i) for n, f, i in casos]), ok=ok_best)
    json.dump(out, open(f"runs/v24/limite_empuje_{a.rango}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
