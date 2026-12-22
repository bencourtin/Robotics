"""Evalúa una política del estudiante frente al experto.

Uso:
    uv run python -m robot_learning.imitation.eval --policy checkpoints/imitation/bc.pt
    uv run python -m robot_learning.imitation.eval --policy checkpoints/imitation/bc.pt --viewer
    # Solo ver a un experto (cualquier checkpoint PPO/SAC), sin estudiante:
    uv run python -m robot_learning.imitation.eval --expert checkpoints/humanoid_sac_long_ckpts/sac_100000_steps.zip --watch-expert
"""

import argparse
import time

import numpy as np

from .expert import DEFAULT_EXPERT, Expert, make_env, rollout
from .policy import MLPPolicy


def evaluate(act_fn, episodes: int = 10, seed: int = 1000) -> tuple[float, float, float]:
    """Retorno medio, desviación y duración media, con semillas distintas a las de las demos."""
    env = make_env()
    rets, lens = [], []
    for ep in range(episodes):
        obs, _, ret = rollout(env, act_fn, seed=seed + ep)
        rets.append(ret)
        lens.append(len(obs))
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(lens))


def view(act_fn, steps: int = 1500) -> None:
    # Visor nativo de MuJoCo (el wrapper de gymnasium falla con la cámara).
    import mujoco.viewer

    env = make_env()
    obs, _ = env.reset()
    u = env.unwrapped
    with mujoco.viewer.launch_passive(u.model, u.data) as viewer:
        for _ in range(steps):
            if not viewer.is_running():
                break
            obs, _, term, trunc, _ = env.step(act_fn(obs))
            if term or trunc:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(u.dt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="estudiante (.pt); no hace falta con --watch-expert")
    ap.add_argument("--expert", default=str(DEFAULT_EXPERT))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--watch-expert", action="store_true", help="abre el visor con el experto y termina")
    args = ap.parse_args()

    if args.watch_expert:
        view(Expert(args.expert).act)
        return
    if args.policy is None:
        ap.error("--policy es obligatorio salvo con --watch-expert")

    student = MLPPolicy.load(args.policy)
    expert = Expert(args.expert)
    for name, fn in [("experto", expert.act), ("estudiante", student.act)]:
        m, s, n = evaluate(fn, args.episodes)
        print(f"{name:11s} retorno {m:8.1f} ± {s:6.1f}   duración {n:6.1f} pasos")
    if args.viewer:
        view(student.act)


if __name__ == "__main__":
    main()
