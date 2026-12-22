"""Política del estudiante: MLP determinista obs -> acción."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, act_low, act_high, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        # Buffers: viajan con el modelo (.to(device), state_dict) sin entrenarse.
        # La normalización es clave: las obs de Humanoid tienen escalas muy distintas.
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("act_low", torch.as_tensor(act_low, dtype=torch.float32))
        self.register_buffer("act_high", torch.as_tensor(act_high, dtype=torch.float32))
        self.hidden = hidden

    def set_normalization(self, obs: np.ndarray) -> None:
        """Fija media/desviación con los datos iniciales (y ya no se tocan)."""
        self.obs_mean.copy_(torch.as_tensor(obs.mean(0)))
        # +1e-6 evita dividir por 0 en dimensiones constantes (p. ej. fuerzas nulas).
        self.obs_std.copy_(torch.as_tensor(obs.std(0) + 1e-6))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Salida cruda (sin recortar): es la que se usa en la pérdida MSE."""
        return self.net((obs - self.obs_mean) / self.obs_std)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.obs_mean.device)
        out = self.forward(x)
        # En ejecución recortamos al rango válido del actuador.
        return torch.max(torch.min(out, self.act_high), self.act_low).cpu().numpy()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "obs_dim": self.net[0].in_features,
                "act_dim": self.net[-1].out_features,
                "hidden": self.hidden,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "MLPPolicy":
        ckpt = torch.load(path, map_location=device)
        sd = ckpt["state_dict"]
        policy = cls(ckpt["obs_dim"], ckpt["act_dim"], sd["act_low"], sd["act_high"], ckpt["hidden"])
        policy.load_state_dict(sd)
        return policy.to(device).eval()


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
