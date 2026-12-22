"""Behavior Cloning: regresión supervisada (obs -> acción del experto).

Uso:
    uv run python -m robot_learning.imitation.bc --epochs 100
"""

import argparse

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .expert import make_env
from .policy import MLPPolicy, default_device


def build_policy(obs: np.ndarray, device: str, hidden: int = 256) -> MLPPolicy:
    env = make_env()
    space = env.action_space
    policy = MLPPolicy(obs.shape[1], space.shape[0], space.low, space.high, hidden)
    policy.set_normalization(obs)
    return policy.to(device)


def fit(policy: MLPPolicy, obs: np.ndarray, actions: np.ndarray, epochs: int,
        lr: float = 1e-3, batch_size: int = 256, val_frac: float = 0.0,
        episode: np.ndarray | None = None, log=print) -> float | None:
    """Entrena `policy` con MSE. Devuelve la pérdida de validación final (si hay).

    La validación se separa *por episodio*, no por transición: transiciones
    consecutivas son casi idénticas y mezclarlas inflaría la métrica.
    """
    device = policy.obs_mean.device
    val_loss = None
    if val_frac > 0 and episode is not None:
        eps = np.unique(episode)
        val_eps = np.random.default_rng(0).choice(eps, max(1, int(len(eps) * val_frac)), replace=False)
        is_val = np.isin(episode, val_eps)
    else:
        is_val = np.zeros(len(obs), bool)

    def tensors(mask):
        return (torch.as_tensor(obs[mask]).to(device), torch.as_tensor(actions[mask]).to(device))

    x_tr, y_tr = tensors(~is_val)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mse = nn.MSELoss()

    for epoch in range(epochs):
        policy.train()
        total = 0.0
        for xb, yb in loader:
            loss = mse(policy(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        if is_val.any():
            policy.eval()
            with torch.no_grad():
                x_v, y_v = tensors(is_val)
                val_loss = mse(policy(x_v), y_v).item()
        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            log(f"  epoch {epoch:4d}  train {total / len(x_tr):.5f}"
                + (f"  val {val_loss:.5f}" if val_loss is not None else ""))
    policy.eval()
    return val_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos/expert_demos.npz")
    ap.add_argument("--out", default="checkpoints/imitation/bc.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()

    data = np.load(args.demos)
    print(f"{len(data['obs'])} transiciones, device={args.device}")
    policy = build_policy(data["obs"], args.device)
    fit(policy, data["obs"], data["actions"], args.epochs, args.lr,
        val_frac=args.val_frac, episode=data["episode"])
    policy.save(args.out)
    print(f"Guardado en {args.out}")


if __name__ == "__main__":
    main()
