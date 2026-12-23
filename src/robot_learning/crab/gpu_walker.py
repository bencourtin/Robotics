"""Clásico ciego (classic.ClassicWalker, gait="auto") POR LOTES en PyTorch, para la GPU.

Es el mismo algoritmo, paso por paso; lo que cambia es la forma de escribirlo:
  - cada variable lleva una dimensión extra N (un robot por mundo): foot[N, 6, 3], phi[N, 6]...
  - los `if` por robot se convierten en máscaras: x = torch.where(condición, a, b).
Se conserva el bucle sobre las 6 patas (no sobre los robots) porque el permiso de despegue es
SECUENCIAL: si L0 despega, L1 ya la cuenta como pata en el aire.

Ganchos para la política residual (todo a cero = clásico puro):
  d_land [N, 6, 2]  desplaza el punto de aterrizaje del vuelo (m, marco del torso)
  d_lift [N, 6]     altura extra de paso (m)
  d_foot [N, 6, 3]  desplaza directamente el pie antes de la IK (m)
"""
from __future__ import annotations

import math

import torch

from .classic import (BETA_RATE, CMD_ACCEL, CTRL_DT, K_HEIGHT, K_PHASE, KI_LEVEL, PHASE_RATE_MAX,
                      SEARCH_MAX, SEARCH_SPEED, SSM_LIFT, TOUCH_N)
from .gait import DOWN, GAITS, LEGS, MAX_STRIDE, ORDER, SWING_TIME, UP
from .robots import V1BODY


# ------------------------------------------------------------------ cinemática por lotes
class LegKin:
    """FK / IK / jacobiano de las 6 patas a la vez (mismas fórmulas que kinematics.py)."""

    def __init__(self, dev, robot=V1BODY):
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        self.links, self.rule = robot.links, robot.knee_rule
        self.base, yaw = t(robot.base), t(robot.yaw)         # [6, 3], [6]
        self.c, self.s = torch.cos(yaw), torch.sin(yaw)
        self.lo, self.hi = t(robot.lo), t(robot.hi)          # [6, 3]

    def _to_torso(self, v):              # rota del marco de la pata al del torso
        x, y = v[..., 0], v[..., 1]
        return torch.stack([self.c * x - self.s * y, self.s * x + self.c * y, v[..., 2]], -1)

    def fk(self, q):                     # q [..., 6, 3] -> pie [..., 6, 3]
        COXA, FEMUR, TIBIA = self.links
        q1, q2, q23 = q[..., 0], q[..., 1], q[..., 1] + q[..., 2]
        r = COXA + FEMUR * torch.cos(q2) + TIBIA * torch.cos(q23)
        h = FEMUR * torch.sin(q2) + TIBIA * torch.sin(q23)
        return self.base + self._to_torso(torch.stack([r * torch.cos(q1), r * torch.sin(q1), -h], -1))

    def ik(self, p):                     # p [..., 6, 3] -> (q recortado, ¿ok?)
        COXA, FEMUR, TIBIA = self.links
        d = p - self.base
        x, y = self.c * d[..., 0] + self.s * d[..., 1], -self.s * d[..., 0] + self.c * d[..., 1]
        q1 = torch.atan2(y, x)
        r, h = torch.hypot(x, y) - COXA, -d[..., 2]
        cb = (r * r + h * h - FEMUR**2 - TIBIA**2) / (2 * FEMUR * TIBIA)
        b = torch.acos(cb.clamp(-1, 1))
        a = torch.atan2(h, r) - torch.atan2(TIBIA * torch.sin(b), FEMUR + TIBIA * torch.cos(b))
        q = torch.stack([q1, a, b], -1)
        qc = torch.minimum(torch.maximum(q, self.lo), self.hi)
        if self.rule:                        # con la rodilla muy plegada, el fémur no puede estar bajo
            f = torch.where(qc[..., 2] > self.rule[0], qc[..., 1].clamp(max=self.rule[1]), qc[..., 1])
            qc = torch.stack([qc[..., 0], f, qc[..., 2]], -1)
        return qc, (cb.abs() <= 1) & ((q - qc).abs().amax(-1) < 1e-6)

    def jt_force(self, q, F):
        """Jᵀ·F con el jacobiano analítico (columnas = d pie / d ángulo)."""
        COXA, FEMUR, TIBIA = self.links
        q1, q2, q23 = q[..., 0], q[..., 1], q[..., 1] + q[..., 2]
        c1, s1 = torch.cos(q1), torch.sin(q1)
        r2, h2 = -FEMUR * torch.sin(q2), FEMUR * torch.cos(q2)      # derivadas de r y h por eslabón
        r3, h3 = -TIBIA * torch.sin(q23), TIBIA * torch.cos(q23)
        r = COXA + FEMUR * torch.cos(q2) + TIBIA * torch.cos(q23)
        z = torch.zeros_like(r)
        cols = [torch.stack([-r * s1, r * c1, z], -1),
                torch.stack([(r2 + r3) * c1, (r2 + r3) * s1, -(h2 + h3)], -1),
                torch.stack([r3 * c1, r3 * s1, -h3], -1)]
        return torch.stack([(self._to_torso(c) * F).sum(-1) for c in cols], -1)


_I, _J = zip(*[(i, j) for i in range(6) for j in range(6) if i != j])


def support_margin(com, P, mask):
    """SSM por lotes. com [N, 2], P [N, 6, 2], mask [N, 6] (qué pies cuentan).

    En vez de construir la envolvente convexa (secuencial), se prueban las 30 aristas dirigidas
    i->j: una arista es del borde si TODOS los demás pies quedan a su izquierda. El margen es la
    menor distancia con signo del CoM a esas aristas.
    """
    a, b = P[:, _I], P[:, _J]                                        # [N, 30, 2]
    e = b - a
    ln = e.norm(dim=-1).clamp_min(1e-6)
    cr = lambda q: e[..., 0] * (q[..., 1] - a[..., 1]) - e[..., 1] * (q[..., 0] - a[..., 0])
    side = torch.stack([cr(P[:, k:k + 1]) for k in range(6)], -1)    # [N, 30, 6]
    ok = ((side >= -1e-7) | ~mask[:, None]).all(-1) & mask[:, _I] & mask[:, _J]
    d = torch.where(ok, cr(com[:, None]) / ln, torch.inf).amin(-1)
    return torch.where(mask.sum(-1) >= 3, d, -torch.inf)


# ------------------------------------------------------------------ controlador
class BatchWalker:
    """N copias del clásico con cambio de marcha automático. Se llama a 100 Hz."""

    def __init__(self, n, dev="cuda:0", lift=0.04, search_max=SEARCH_MAX, robot=V1BODY):
        K = robot.K
        self.robot, self.stride, self.search_v, self.ssm = robot, MAX_STRIDE * K, SEARCH_SPEED * K, SSM_LIFT * K
        self.n, self.dev, self.lift, self.search_max = n, dev, lift, search_max
        self.kin = LegKin(dev, robot)
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        self.off = t([[float(GAITS[g].offsets[l]) for l in LEGS] for g in ORDER])   # [marcha, pata]
        self.betas = t([GAITS[g].beta for g in ORDER])
        self.vmax = [GAITS[g].max_speed * K for g in ORDER]
        self.p0 = self.kin.fk(t([robot.stand] * 6))
        z = lambda *s, **k: torch.zeros(n, *s, device=dev, **k)
        self.cmd, self.phi, self.phi_ref, self.beta = z(3), z(6), z(), z()
        self.gait = z(dtype=torch.long)
        self.p_nom, self.foot, self.start = z(6, 3), z(6, 3), z(6, 3)
        self.in_swing, self.touched, self.search = (z(6, dtype=torch.bool) for _ in range(3))
        self.sigma = z(6)
        self.freeze = z(dtype=torch.bool)       # True: ninguna pata nueva despega (para detenerse)
        self.tilt, self.q_prev, self.fresh = z(2), z(18), z(dtype=torch.bool)
        self.ik_ok = torch.ones(n, 6, dtype=torch.bool, device=dev)

    def reset(self, ids, com_body):
        """ids: índices de los robots a reiniciar; com_body [len(ids), 3]: CoM en el marco del torso."""
        self.gait[ids] = 0
        self.beta[ids] = self.betas[0]
        self.phi[ids] = self.off[0]
        self.phi_ref[ids] = 0.0
        self.cmd[ids] = 0.0
        shift = com_body * self.robot.com_shift
        shift[:, 2] = 0
        self.p_nom[ids] = self.p0 + shift[:, None]
        self.foot[ids] = self.p_nom[ids]
        self.start[ids] = self.p_nom[ids]
        self.in_swing[ids] = False
        self.touched[ids] = True
        self.search[ids] = False
        self.tilt[ids] = 0.0
        self.fresh[ids] = True          # primer ciclo: sin velocidad objetivo

    @staticmethod
    def _body_v(p, c):
        """v + ω × p para cada pata: p [N, 6, 3], c [N, 3]."""
        return torch.stack([c[:, None, 0] - c[:, None, 2] * p[..., 1],
                            c[:, None, 1] + c[:, None, 2] * p[..., 0], torch.zeros_like(p[..., 0])], -1)

    def control(self, cmd_t, touch, R, com_body, q_leg, bias_leg, d_land=None, d_lift=None, d_foot=None):
        """cmd_t [N,3], touch [N,6], R [N,3,3] torso->mundo, com_body [N,3], q_leg y bias_leg [N,6,3].
        Devuelve (q, qd, tau_ff) de las patas, [N, 18] cada uno."""
        dt, w = CTRL_DT, torch.where
        self.cmd += (cmd_t - self.cmd).clamp(-CMD_ACCEL * dt, CMD_ACCEL * dt)
        cmd = self.cmd.clone()
        speed = self._body_v(self.p_nom, cmd).norm(dim=-1).amax(1)
        # Marcha automática con histéresis (gait.select_gait): subir y luego bajar.
        dem = self._body_v(self.p_nom, cmd_t).norm(dim=-1).amax(1)
        g = self.gait
        for i in (0, 1):
            g = w((g == i) & (dem > UP * self.vmax[i]), i + 1, g)
        for i in (2, 1):
            g = w((g == i) & (dem < DOWN * self.vmax[i - 1]), i - 1, g)
        self.gait = g
        self.beta += (self.betas[g] - self.beta).clamp(-BETA_RATE * dt, BETA_RATE * dt)
        T = SWING_TIME / (1 - self.beta)
        ts = self.beta * T
        cmd *= (self.stride / (speed * ts).clamp_min(1e-9)).clamp(max=1.0)[:, None]

        # Osciladores de fase. Se guardan envueltos en [0, 1): en float32 una fase que crece sin
        # límite perdería precisión (y la retención "justo antes del despegue" dejaría de funcionar).
        self.phi_ref = (self.phi_ref + dt / T) % 1.0
        e = (self.off[g] - (self.phi - self.phi_ref[:, None]) + 0.5) % 1.0 - 0.5
        self.phi = (self.phi + (dt / T)[:, None] * (1 + (K_PHASE * e).clamp(-PHASE_RATE_MAX, PHASE_RATE_MAX))) % 1.0

        sw_frac = 1 - self.beta
        v_nom = self._body_v(self.p_nom, cmd)
        v_foot = -self._body_v(self.foot, cmd)
        loaded = touch > self.robot.touch_n
        land = self.p_nom + v_nom * ts[:, None, None] / 2
        if d_land is not None:
            land = torch.cat([land[..., :2] + d_land, land[..., 2:]], -1)
        lift = self.lift if d_lift is None else self.lift + d_lift
        lift = lift if torch.is_tensor(lift) else torch.full_like(touch, lift)
        for k in range(6):
            frac = self.phi[:, k]
            swing = frac < sw_frac
            # Permiso de despegue: los pies que quedarían apoyados deben sostener el CoM con margen.
            sup = ~self.in_swing | self.touched
            sup = sup & (torch.arange(6, device=self.dev) != k)
            hold = swing & ~self.in_swing[:, k] & ((support_margin(com_body[:, :2], self.foot[..., :2], sup) < self.ssm) | self.freeze)
            frac = w(hold, 1 - 1e-6, frac)
            self.phi[:, k] = frac
            swing = swing & ~hold
            sig = w(swing, frac / sw_frac, (frac - sw_frac) / self.beta)
            self.sigma[:, k] = sig
            foot, up = self.foot[:, k], swing & ~self.in_swing[:, k]
            self.start[:, k] = w(up[:, None], foot, self.start[:, k])
            touched = self.touched[:, k] & ~up
            # Vuelo: Hermite con "ground speed matching" y altura de paso tipo coseno.
            ps, pe, vs, s = self.start[:, k], land[:, k], -v_nom[:, k] * SWING_TIME, sig[:, None]
            h01 = 3 * s**2 - 2 * s**3
            fly = (1 - h01) * ps + h01 * pe + ((s**3 - 2 * s**2 + s) + (s**3 - s**2)) * vs
            fly = torch.cat([fly[:, :2], ps[:, 2:] + (pe[:, 2:] - ps[:, 2:]) * h01
                             + (lift[:, k] * 0.5 * (1 - torch.cos(2 * math.pi * sig)))[:, None]], -1)
            if self.robot.swing_out:
                rad = self.p_nom[:, k, :2] - self.kin.base[k, :2]
                rad = rad / rad.norm(dim=-1, keepdim=True)
                fly[:, :2] += rad * (self.robot.swing_out * lift[:, k] * 0.5 * (1 - torch.cos(2 * math.pi * sig))).clamp(0, 0.05)[:, None]
            stance_p = foot + v_foot[:, k] * dt
            # Apoyo: contacto tardío -> buscar suelo; pie sin carga -> bajar despacio.
            landing = ~swing & self.in_swing[:, k]
            on, low = loaded[:, k], stance_p[:, 2] < self.p_nom[:, k, 2] - self.search_max
            search = w(landing, ~touched & ~on, self.search[:, k])
            stop = search & (on | low)
            down = w(search & ~stop, self.search_v, w(~search & ~on & ~low, 0.3 * self.search_v, 0.0))
            stance_p[:, 2] -= w(swing, 0.0, down) * dt
            flying = swing & ~touched
            self.foot[:, k] = w(flying[:, None], fly, stance_p)
            self.search[:, k] = w(swing, self.search[:, k], search & ~stop)
            self.touched[:, k] = touched | (flying & (sig > 0.5) & on)      # contacto temprano
            self.in_swing[:, k] = swing

        # Regulación de altura (media de los apoyos -> nominal) y nivelación con la IMU.
        st = (~self.in_swing | self.touched).float()
        err = ((self.foot[..., 2] - self.p_nom[..., 2]) * st).sum(1) / st.sum(1).clamp_min(1)
        dz = -K_HEIGHT * err * dt
        self.foot[..., 2] += dz[:, None]
        self.start[..., 2] += dz[:, None]
        gb = -R[:, 2]                                   # gravedad en el marco del torso
        self.tilt = (self.tilt + KI_LEVEL * gb[:, :2] * dt).clamp(-self.robot.tilt_max, self.robot.tilt_max)

        p = self.foot.clone()
        if d_foot is not None:
            p += d_foot
        p[..., 2] -= self.tilt[:, None, 0] * p[..., 0] + self.tilt[:, None, 1] * p[..., 1]
        q, self.ik_ok = self.kin.ik(p)
        q = q.reshape(self.n, 18)
        qd = w(self.fresh[:, None], 0.0, (q - self.q_prev) / dt)
        self.q_prev = q.clone()
        self.fresh = torch.zeros_like(self.fresh)
        # Feedforward de carga: tau = g(q) - Jᵀ·F, con F vertical medida por el sensor del pie.
        F = touch[..., None] * R[:, 2][:, None]
        tau = bias_leg - self.kin.jt_force(q_leg, F)
        return q, qd, tau.reshape(self.n, 18)
