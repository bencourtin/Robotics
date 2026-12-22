"""Examen: clásico determinista (línea base) o política residual, en terrenos NUNCA vistos.

  --bank train    mismos tipos que el entrenamiento, pero parcelas generadas con otra semilla
  --bank heldout  TIPOS que la política nunca vio

Éxito = 20 s sin caerse y al menos el 80 % del recorrido pedido (2 m a 0.10 m/s).
Uso: PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.gpu_eval --bank heldout [--policy x.pt]
"""
import argparse
import json

import numpy as np
import torch


def evaluate(bank="train", policy=None, reps=10, seed=1000, speed=0.10, claws=False, hard=1.0, cfg=None):
    import warp as wp
    wp.config.quiet = True
    from .gpu_env import CONFIGS, V1, CrabEnv
    from .robots import ROBOTS
    from .gpu_ppo import Policy
    from .terrain_bank import HELDOUT, LEVELS, TRAIN, Bank
    kinds = list(dict.fromkeys(TRAIN)) if bank == "train" else HELDOUT
    ck = torch.load(policy) if policy else {}
    cfg = ck.get("cfg", V1) if policy else CONFIGS[cfg or "v1"]
    rb = ROBOTS[cfg.get("robot", "v1")]
    K = rb.K          # terreno y velocidad, a la escala del robot
    B = Bank(kinds, seed, hard=hard, scale=K, flat=rb.flat)
    L, C, _ = np.meshgrid(np.arange(LEVELS), np.arange(len(kinds)), np.arange(reps), indexing="ij")
    env = CrabEnv(L.size, B, seed=seed, curriculum=False, fixed=(L.ravel(), C.ravel()), claws=claws, cfg=cfg)
    env.eval_cmd, env.ep_s = speed * K, 2.0 / speed      # siempre 2 m: no sale de su parcela
    env.reset(torch.arange(env.n, device="cuda"))
    pol = None
    if policy:
        pol = Policy(ck["nobs"], ck["nact"]).cuda()
        pol.load_state_dict(ck["policy"])
    alive = torch.ones(env.n, dtype=torch.bool, device="cuda")
    ok = torch.zeros_like(alive)
    acc = {k: torch.zeros(env.n, device="cuda") for k in ("jerk", "impact", "slip", "power", "trench", "steps", "adv")}
    o = env.obs()
    for _ in range(int(round(env.ep_s / 0.02))):
        a = pol.act(o) if pol else torch.zeros(env.n, 24, device="cuda")
        o, _, done, i = env.step(a)
        for k in ("jerk", "impact", "slip", "power", "trench"):
            acc[k] += i[k] * alive
        acc["steps"] += alive
        acc["adv"] = torch.where(alive, i["ratio"], acc["adv"])
        ok |= alive & i["timeout"] & (i["ratio"] > 0.8)
        alive &= ~done                              # solo cuenta el primer episodio de cada robot
    f = lambda x: x.float().cpu().numpy().reshape(L.shape)
    S = f(ok).mean(-1)
    st = f(acc["steps"])
    sm = {k: float((f(acc[k]) / st)[f(ok) > 0].mean()) for k in ("jerk", "impact", "slip", "power")}
    return dict(kinds=kinds, success=S.tolist(), overall=float(S.mean()), smooth=sm,
                trench=float((f(acc["trench"]) / st).mean()), advance=float(f(acc["adv"]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="train")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--pinzas", action="store_true", help="las pinzas chocan con el terreno")
    ap.add_argument("--hard", type=float, default=1.0, help="1.6 = examen difícil (zanjas de 17 cm, escalones de 16)")
    ap.add_argument("--cfg", default="v1", help="robot del clásico cuando no hay política")
    ap.add_argument("--vel", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = evaluate(a.bank, a.policy, a.reps, claws=a.pinzas, hard=a.hard, speed=a.vel, cfg=a.cfg)
    print(f"{'política ' + a.policy if a.policy else 'CLÁSICO (línea base)'} | tipos: {a.bank}, dificultad {a.hard}, {a.vel} m/s{' | pinzas chocan' if a.pinzas else ''}")
    print(f"{'% de éxito por nivel':<20}" + "".join(f"{l:>5}" for l in range(10)) + "   media")
    for c, k in enumerate(r["kinds"]):
        s = [row[c] for row in r["success"]]
        print(f"{k:<20}" + "".join(f"{100*x:5.0f}" for x in s) + f"   {100*np.mean(s):4.0f}%")
    print(f"TOTAL {100*r['overall']:.1f}% | avance medio {100*r['advance']:.0f}% de lo pedido | pies en zanja {r['trench']:.3f}"
          f" | (solo éxitos) jerk {r['smooth']['jerk']:.0f} m/s³, impacto {r['smooth']['impact']:.3f}, desliz. {100*r['smooth']['slip']:.1f}, potencia {r['smooth']['power']:.1f} W")
    if a.out:
        json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
