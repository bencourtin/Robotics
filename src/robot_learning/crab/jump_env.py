"""RL del SALTO: agacharse, impulsarse, volar con los seis pies en el aire y caer de pie.

Como en la caminata, la política corrige una referencia: el mejor impulso de lazo abierto encontrado en
skills.search_jump (agachada 5 cm, extensión 9 cm, recoger 12 cm; llega a ~3 cm).

  Orden      distancia del salto hacia delante, 0 a 25 cm (0 = en el sitio)
  Acción     desplazamiento de cada pie en x, y, z (18), a 50 Hz
  Episodio   2 s: 0.3 de pie y agachándose, 0.2 de impulso, vuelo, caída y volver a la postura
  Éxito      los seis pies en el aire >= 0.1 s, caer a menos de 5 cm de lo pedido y quedar de pie
"""
from __future__ import annotations

import torch
import warp as wp

from .gpu_env import V2, CrabEnv
from .terrain_bank import Bank

T_CROUCH, T_PUSH, T_LAND, T_END = 0.40, 0.60, 1.20, 2.0
REW = dict(height=8.0, air=3.0, dist=2.5, pose=1.0, still=0.5, tilt=-1.5, drift=-3.0, ang=-0.05, act_rate=-0.05, act=-0.02,
           impact=-0.04, power=-0.0004, fall=-40.0)
JUMP = {**V2, "rew": REW, "env": "jump", "std": 0.15, "act": (0.06, 0.05, 0.08), "hard": 1.0}


class JumpEnv(CrabEnv):
    def __init__(self, n=2048, bank=None, seed=0, cfg=JUMP, **kw):
        self.goal = torch.zeros(n, device=kw.get("dev", "cuda:0"))
        self.air = torch.zeros_like(self.goal)
        self.act = torch.zeros(n, 18, device=self.goal.device)
        self.goal_fixed = None
        super().__init__(n, bank or Bank(["plano"] * 4, seed, zrange=(-0.1, 0.1)), seed, cfg=cfg, curriculum=False, **{k: v for k, v in kw.items() if k != "curriculum"})
        self.act = torch.zeros(n, 18, device=self.dev)
        self.nact, self.nobs = 18, self.obs().shape[1]

    def reset(self, ids):
        super().reset(ids)
        k = len(ids)
        if k == 0:
            return
        g = 0.25 * torch.rand(k, device=self.dev)
        g[torch.rand(k, device=self.dev) < 0.2] = 0.0
        self.goal[ids] = g if self.goal_fixed is None else self.goal_fixed
        self.air[ids] = 0.0

    def _reference(self, t):
        """Altura pedida al cuerpo respecto a la de pie (m), por robot."""
        c = 0.05 * (0.5 - 0.5 * torch.cos(torch.pi * (t / T_CROUCH).clamp(0, 1)))
        z = torch.where(t < T_CROUCH, -c, torch.full_like(t, 0.09))
        return torch.where(t >= T_PUSH, torch.where(t < T_PUSH + 0.18, -0.03, 0.0), z)

    def _local(self):
        """Avance y desvío desde la salida, en el rumbo inicial."""
        d = self.qpos[:, :2] - self.start
        c, s = torch.cos(self.heading), torch.sin(self.heading)
        return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]

    def obs(self):
        R = self._R()
        t = self.t * 0.02
        x, y = self._local()
        vb = torch.einsum("nji,nj->ni", R, self.qvel[:, :3])
        ph = torch.stack([(t < T_CROUCH), (t >= T_CROUCH) & (t < T_PUSH), (t >= T_PUSH) & (t < T_LAND), t >= T_LAND], 1).float()
        return torch.cat([-R[:, 2], self.qvel[:, 3:6] * 0.3, vb, self.qpos[:, self.qadr], self.qvel[:, self.vadr] * 0.1,
                          (self.sens[:, self.i_touch] / self.w_foot).clamp(0, 4) * 0.5, ph, t[:, None], self.goal[:, None] * 5,
                          (self.goal - x)[:, None] * 5, y[:, None] * 5, (self.qpos[:, 2:3] - self.height(self.qpos[:, :2])[:, None]) * 4,
                          self.act], 1)

    def step(self, a):
        a = a.clamp(-1, 1)
        S = torch.tensor(self.cfg["act"], device=self.dev)
        prev = self.act.clone()
        impact, power = torch.zeros(self.n, device=self.dev), torch.zeros(self.n, device=self.dev)
        for sub in range(2):
            u = (prev + (a - prev) * (sub + 1) / 2).reshape(self.n, 6, 3) * S
            foot = self.walker.p0 + u
            foot[..., 2] -= self._reference(self.t * 0.02 + 0.01 * sub)[:, None]
            q, _ = self.walker.kin.ik(foot)
            q = q.reshape(self.n, 18)
            fresh = (self.t == 0) & (sub == 0)
            self.qd_t[:, :18] = torch.where(fresh[:, None], 0.0, (q - self.q_t[:, :18]) / 0.01).clamp(-6, 6)
            self.q_t[:, :18], self.ff[:, :18] = q, 0.0
            if self.dev != "cpu":
                wp.synchronize()
            self.sim.step(self.robot.substeps)
            if self.dev != "cpu":
                wp.synchronize()
            touch = self.sens[:, self.i_touch]
            on = touch > 3.0
            impact += ((touch / self.w_foot - 3).clamp(min=0) * (on & ~self.prev_on)).sum(1)
            power += (self.frc[:, :18] * self.qvel[:, self.vadr]).abs().sum(1) / 2
            self.prev_on = on
        self.t += 1
        t = self.t * 0.02
        R = self._R()
        feet = self.geom[:, self.foot_g]
        clear = (feet[..., 2] - 0.022 - self.height(feet[..., :2])).amin(1)           # pie más bajo
        flying = (clear > 0.004) & ~on.any(1) & (t > T_CROUCH) & (t < T_LAND + 0.1)
        self.air += flying * 0.02
        x, y = self._local()
        late = (t > T_LAND).float()
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        dyaw = (yaw - self.heading + torch.pi) % (2 * torch.pi) - torch.pi
        bad = ~torch.isfinite(self.qpos).all(1)
        fell = (R[:, 2, 2] < 0.6) | (self.qpos[:, 2] < self.height(self.qpos[:, :2]) + 0.07) | bad
        terms = dict(height=flying * (clear / 0.05).clamp(0, 2), air=flying.float(), dist=late * torch.exp(-(x - self.goal) ** 2 / 0.002),
                     pose=late * torch.exp(-((self.qpos[:, self.qadr] - self.q0[self.qadr]) ** 2).sum(1) / 0.5),
                     still=late * torch.exp(-(self.qvel[:, :6] ** 2).sum(1) / 0.1), tilt=1 - R[:, 2, 2], drift=y.abs() + 0.3 * dyaw.abs(),
                     ang=(self.qvel[:, 3:6] ** 2).sum(1).clamp(max=20), act_rate=((a - self.act) ** 2).sum(1), act=(a ** 2).sum(1),
                     impact=impact.clamp(max=15), power=power.clamp(max=600), fall=fell.float())
        terms = {k: torch.nan_to_num(v, 0.0, 0.0, 0.0) for k, v in terms.items()}
        rew = sum(self.rew[k] * v for k, v in terms.items())
        self.act = a.clone()
        timeout = t >= T_END
        ok = (self.air >= 0.1) & ((x - self.goal).abs() < 0.05)
        info = dict(terms=terms, fell=fell, timeout=timeout & ~fell, ratio=ok.float(), level=self.level.clone(), col=self.col,
                    air=self.air.clone(), clear=clear, x=x, goal=self.goal.clone(), dist=x)
        done = fell | timeout
        self.reset(done.nonzero()[:, 0])
        return self.obs(), rew, done, info
