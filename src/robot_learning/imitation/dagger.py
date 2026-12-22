"""DAgger (Dataset Aggregation, Ross et al. 2011).

Problema de BC: el estudiante comete pequeños errores, llega a estados que el
experto nunca visitó y ahí no sabe qué hacer (error compuesto). DAgger lo
arregla: el estudiante conduce, el experto solo *etiqueta* lo que ve, y esos
datos se agregan al dataset.

Uso:
    uv run python -m robot_learning.imitation.dagger --iterations 10
    uv run python -m robot_learning.imitation.dagger --iterations 15 --final-retrain
"""

import argparse

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from .bc import build_policy, fit
from .eval import evaluate
from .expert import DEFAULT_EXPERT, Expert, make_env, rollout
from .policy import default_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos/expert_demos.npz")
    ap.add_argument("--expert", default=str(DEFAULT_EXPERT))
    ap.add_argument("--out", default="checkpoints/imitation/dagger.pt")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--episodes-per-iter", type=int, default=30)
    ap.add_argument("--eval-episodes", type=int, default=20,
                    help="episodios para elegir el mejor checkpoint (más = menos ruido)")
    ap.add_argument("--eval-seed", type=int, default=5000,
                    help="semillas de validación; distintas a las de eval.py (1000+) para no sesgar")
    ap.add_argument("--final-retrain", action="store_true",
                    help="al final, entrena desde cero con TODO el dataset y lo guarda como *_retrain.pt")
    ap.add_argument("--epochs-final", type=int, default=150)
    ap.add_argument("--epochs-first", type=int, default=100, help="epochs de la iteración 0 (BC)")
    ap.add_argument("--epochs-iter", type=int, default=30, help="epochs por iteración posterior")
    ap.add_argument("--beta-decay", type=float, default=0.5,
                    help="beta_i = decay**i: prob. de que el experto ejecute la acción")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--logdir", default="runs/imitation/dagger")
    args = ap.parse_args()

    expert, env = Expert(args.expert), make_env()
    rng = np.random.default_rng(0)
    writer = SummaryWriter(args.logdir)

    data = np.load(args.demos)
    obs, acts = data["obs"], data["actions"]
    policy = build_policy(obs, args.device)  # normalización fijada con las demos iniciales

    best = -np.inf
    for it in range(args.iterations + 1):
        # 1) Entrenar con TODO el dataset acumulado (aggregation), continuando
        #    desde los pesos anteriores en vez de reiniciar.
        print(f"[iter {it}] dataset: {len(obs)} transiciones")
        fit(policy, obs, acts, args.epochs_first if it == 0 else args.epochs_iter)

        # 2) Evaluar al estudiante puro (sin mezcla con el experto).
        ret, std, length = evaluate(policy.act, episodes=args.eval_episodes, seed=args.eval_seed)
        print(f"[iter {it}] estudiante: retorno {ret:.1f} ± {std:.1f}, duración {length:.0f}")
        writer.add_scalar("eval/return", ret, it)
        writer.add_scalar("eval/length", length, it)
        writer.add_scalar("data/size", len(obs), it)
        if ret > best:
            best = ret
            policy.save(args.out)
        if it == args.iterations:
            break

        # 3) Recolectar: política mezclada. Con prob. beta controla el experto,
        #    si no el estudiante. beta baja con las iteraciones. En TODOS los
        #    pasos etiquetamos el estado con la acción del experto.
        beta = args.beta_decay ** it
        new_obs, new_acts = [], []
        for ep in range(args.episodes_per_iter):
            def mixed(o):
                new_obs.append(o)
                expert_action = expert.act(o)
                new_acts.append(expert_action)
                return expert_action if rng.random() < beta else policy.act(o)

            rollout(env, mixed, seed=10_000 + it * 100 + ep)
        obs = np.concatenate([obs, np.asarray(new_obs, np.float32)])
        acts = np.concatenate([acts, np.asarray(new_acts, np.float32)])

    print(f"Mejor retorno del estudiante: {best:.1f} -> {args.out}")

    if args.final_retrain:
        # Un estudiante nuevo, entrenado una sola vez con todos los datos
        # agregados: evita arrastrar los pesos de iteraciones anteriores.
        print(f"[retrain] desde cero con {len(obs)} transiciones")
        fresh = build_policy(obs, args.device)
        fit(fresh, obs, acts, args.epochs_final)
        ret, std, length = evaluate(fresh.act, episodes=args.eval_episodes, seed=args.eval_seed)
        print(f"[retrain] retorno {ret:.1f} ± {std:.1f}, duración {length:.0f}")
        writer.add_scalar("eval/return_retrain", ret, args.iterations)
        out = args.out.replace(".pt", "_retrain.pt")
        fresh.save(out)
        print(f"Guardado en {out}")
        np.savez_compressed(args.out.replace(".pt", "_data.npz"), obs=obs, actions=acts)


if __name__ == "__main__":
    main()
