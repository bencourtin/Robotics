"""Genera demostraciones con el experto y las guarda en un .npz.

Uso:
    uv run python -m robot_learning.imitation.collect --episodes 50
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import trange

from .expert import DEFAULT_EXPERT, Expert, make_env, rollout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default=str(DEFAULT_EXPERT))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="data/demos/expert_demos.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env, expert = make_env(), Expert(args.expert)
    obs_l, act_l, ep_l, returns = [], [], [], []
    for ep in trange(args.episodes, desc="demos"):
        obs, act, ret = rollout(env, expert.act, seed=args.seed + ep)
        obs_l.append(obs)
        act_l.append(act)
        ep_l.append(np.full(len(obs), ep, np.int32))  # id de episodio (para split)
        returns.append(ret)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=np.concatenate(obs_l),
        actions=np.concatenate(act_l),
        episode=np.concatenate(ep_l),
        returns=np.asarray(returns, np.float32),
    )
    lens = [len(o) for o in obs_l]
    print(f"{args.out}: {sum(lens)} transiciones, {args.episodes} episodios")
    print(f"Experto -> retorno {np.mean(returns):.1f} ± {np.std(returns):.1f}, "
          f"duración media {np.mean(lens):.0f} pasos")


if __name__ == "__main__":
    main()
