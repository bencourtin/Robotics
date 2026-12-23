"""RL del SALTO: agacharse, impulsarse, volar con los seis pies en el aire y caer de pie.

Como en la caminata, la política corrige una referencia: el mejor impulso de lazo abierto encontrado en
skills.search_jump (agachada 5 cm, extensión 9 cm, recoger 12 cm; llega a ~3 cm).

  Orden      distancia del VUELO hacia delante, 0 a 8 cm (0 = en el sitio)
  Acción     desplazamiento de cada pie en x, y, z (18), a 50 Hz
  Episodio   2 s: 0.3 de pie y agachándose, 0.2 de impulso, vuelo, caída y volver a la postura
  Éxito      UN solo vuelo de >= 0.12 s, sin rebotes, a menos de 3 cm de lo pedido, y quedar de pie

La primera versión (salto1) premiaba cualquier instante con los seis pies en el aire: aprendió a dar unos once
rebotes seguidos. Ahora solo cuenta el primer vuelo tras el impulso; todo otro despegue se castiga y la
distancia se mide entre el despegue y el aterrizaje.
La segunda (salto2) voló una sola vez, pero antes se arrastraba hasta 32 cm para tomar impulso: ahora moverse
más de 3 cm antes de despegar también cuesta (`run`), y los 12-15 cm, que no lograba, salen del rango.
"""
from __future__ import annotations

import torch
import warp as wp

from .gpu_env import V2, CrabEnv
from .terrain_bank import Bank

T_CROUCH, T_PUSH, T_LAND, T_END = 0.40, 0.60, 1.20, 2.0
REW = dict(height=8.0, air=3.0, dist=2.5, stay=1.0, hop=-4.0, run=-30.0, pose=1.0, still=0.5, tilt=-1.5, drift=-3.0, ang=-0.05, act_rate=-0.05,
           act=-0.02, impact=-0.15, power=-0.0004, fall=-40.0)
JUMP = {**V2, "rew": REW, "env": "jump", "std": 0.15, "act": (0.06, 0.05, 0.08), "hard": 1.0}


class JumpEnv(CrabEnv):
    def __init__(self, n=2048, bank=None, seed=0, cfg=JUMP, **kw):
        self.goal = torch.zeros(n, device=kw.get("dev", "cuda:0"))
        self.air = torch.zeros_like(self.goal)
        self.act = torch.zeros(n, 18, device=self.goal.device)
        self.goal_fixed = None
        self.x_up, self.x_land = torch.zeros_like(self.goal), torch.zeros_like(self.goal)     # avance al despegar / aterrizar
        self.landed, self.hops = torch.zeros_like(self.goal), torch.zeros_like(self.goal)
        self.was_up = torch.zeros_like(self.goal, dtype=torch.bool)
        super().__init__(n, bank or Bank(["plano"] * 4, seed, zrange=(-0.1, 0.1)), seed, cfg=cfg, curriculum=False, **{k: v for k, v in kw.items() if k != "curriculum"})
        self.act = torch.zeros(n, 18, device=self.dev)
        self.nact, self.nobs = 18, self.obs().shape[1]

    def reset(self, ids):
        super().reset(ids)
        k = len(ids)
        if k == 0:
            return
        g = 0.08 * torch.rand(k, device=self.dev)
        g[torch.rand(k, device=self.dev) < 0.2] = 0.0
        self.goal[ids] = g if self.goal_fixed is None else self.goal_fixed
        for v in (self.air, self.x_up, self.x_land, self.landed, self.hops):
            v[ids] = 0.0
        self.was_up[ids] = False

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
                          self.landed[:, None], self.air[:, None] * 5, self.act], 1)

    def step(self, a):
        a = a.clamp(-1, 1)
        S = torch.tensor(self.cfg["act"], device=self.dev)
        prev = self.act.clone()
        down = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        total = torch.zeros(self.n, device=self.dev)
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
            on = touch > 0.5
            down = down | on.any(1)
            total = torch.maximum(total, touch.sum(1))
            power += (self.frc[:, :18] * self.qvel[:, self.vadr]).abs().sum(1) / 2
            self.prev_on = on
        self.t += 1
        t = self.t * 0.02
        R = self._R()
        feet = self.geom[:, self.foot_g]
        clear = (feet[..., 2] - 0.022 - self.height(feet[..., :2])).amin(1)           # pie más bajo
        up = ~down & (clear > 0.001)                    # ningún pie tocó en estos 20 ms
        x, y = self._local()
        valid = up & (self.landed == 0) & (t > T_CROUCH)
        self.x_up = torch.where(valid & (self.air == 0), x, self.x_up)
        self.air += valid * 0.02
        touchdown = ~up & (self.landed == 0) & (self.air > 0)
        self.x_land = torch.where(touchdown, x, self.x_land)
        self.landed = torch.maximum(self.landed, touchdown.float())
        bad_up = up & ~valid
        self.hops += (bad_up & ~self.was_up).float()
        self.was_up = up
        flight = self.x_land - self.x_up
        impact = (total / self.weight - 3).clamp(min=0)
        late = (t > T_LAND).float()
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        dyaw = (yaw - self.heading + torch.pi) % (2 * torch.pi) - torch.pi
        bad = ~torch.isfinite(self.qpos).all(1)
        fell = (R[:, 2, 2] < 0.6) | (self.qpos[:, 2] < self.height(self.qpos[:, :2]) + 0.07) | bad
        terms = dict(height=valid * (clear / 0.05).clamp(0, 3), air=valid.float(), dist=self.landed * torch.exp(-(flight - self.goal) ** 2 / 0.001),
                     stay=self.landed * torch.exp(-(x - self.x_land) ** 2 / 0.001), hop=bad_up.float(),
                     run=(self.landed == 0) * (self.air == 0) * (x.abs() - 0.03).clamp(min=0),
                     pose=late * torch.exp(-((self.qpos[:, self.qadr] - self.q0[self.qadr]) ** 2).sum(1) / 0.5),
                     still=late * torch.exp(-(self.qvel[:, :6] ** 2).sum(1) / 0.1), tilt=1 - R[:, 2, 2], drift=y.abs() + 0.3 * dyaw.abs(),
                     ang=(self.qvel[:, 3:6] ** 2).sum(1).clamp(max=20), act_rate=((a - self.act) ** 2).sum(1), act=(a ** 2).sum(1),
                     impact=impact.clamp(max=15), power=power.clamp(max=600), fall=fell.float())
        terms = {k: torch.nan_to_num(v, 0.0, 0.0, 0.0) for k, v in terms.items()}
        rew = sum(self.rew[k] * v for k, v in terms.items())
        self.act = a.clone()
        timeout = t >= T_END
        ok = (self.air >= 0.12) & (self.hops == 0) & (self.landed > 0) & ((flight - self.goal).abs() < 0.03) & (self.x_up.abs() < 0.06)
        info = dict(terms=terms, fell=fell, timeout=timeout & ~fell, ratio=ok.float(), level=self.level.clone(), col=self.col,
                    air=self.air.clone(), clear=clear, x=flight, hops=self.hops.clone(), goal=self.goal.clone(), dist=x)
        done = fell | timeout
        self.reset(done.nonzero()[:, 0])
        return self.obs(), rew, done, info
