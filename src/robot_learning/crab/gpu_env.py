"""Entorno de RL en GPU: clásico ciego + corrección aprendida (residual) sobre terreno aleatorio.

  Acción (24, a 50 Hz) = 4 por pata, en espacio de PIE (no de articulaciones):
      Δx, Δy del punto de aterrizaje · altura extra de paso · Δz del pie
  Con acción 0 el robot es exactamente el clásico determinista (la línea base).

  Observación = estado del cuerpo + articulaciones + estado de la marcha + acción anterior
                + 25 alturas del terreno alrededor de donde va a pisar cada pata.

  Recompensa = avanzar como se pide − brusquedad (cambios de acción, sacudidas, golpes al pisar,
               deslizamiento, balanceo) − pisar zanjas − golpear con la tibia − caerse.

  Currículo: quien recorre lo pedido sube de nivel; quien no avanza, baja.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch
import warp as wp

from .gait import LEGS
from .gpu_bench import GpuSim
from .gpu_walker import BatchWalker
from .model import F_ALU, F_RUBBER, FOOT_R, LEG_R, TIBIA, build_xml, stand_ctrl, stand_height
from .servo import Servos, place_standing
from .terrain_bank import LEVELS, RES, TRAIN, TRAIN3, Bank

EP_S = 20.0                     # s por episodio
GRID = torch.stack(torch.meshgrid(torch.arange(-2, 3), torch.arange(-2, 3), indexing="ij"), -1).reshape(-1, 2) * 0.04
REW = dict(track=1.0, yaw=0.3, progress=0.6, act_rate=-0.04, act=-0.01, jerk=-0.0015, ang=-0.15, vz=-2.0,
           impact=-0.03, slip=-0.8, power=-0.004, trench=-0.4, shin=-0.1, fall=-25.0)
# Configuración de cada ronda. Se guarda DENTRO del punto de control: así una política siempre se
# examina con el mismo robot con el que se entrenó.
#   land, lift, dz  m por unidad de acción (aterrizaje, altura extra de paso, altura del pie)
#   search          cuánto puede bajar un pie buscando suelo
#   carry           pinzas recogidas en postura de transporte;  hard: dificultad del nivel 9
V1 = dict(land=0.07, lift=0.08, dz=0.03, search=0.04, carry=False, claws=False, hard=1.0, rew=REW)
V2 = dict(land=0.11, lift=0.14, dz=0.07, search=0.09, carry=True, claws=True, hard=1.6,
          rew={**REW, "jerk": -0.0025, "power": -0.008, "impact": -0.06})
# v2 tenía un incentivo perverso: con el ruido de exploración (triplica las sacudidas) caminar daba
# -0.47 por paso, quedarse quieto +0.31, y caer solo costaba -25 una vez: en terreno difícil convenía
# caerse. Regla: con ruido incluido, caminar > quieto > caer. (Medido en v2b: +0.86, +0.42, -60.)
V2B = {**V2, "rew": {**V2["rew"], "track": 1.5, "progress": 1.0, "jerk": -0.0008, "power": -0.005,
                     "impact": -0.03, "fall": -60.0}}
# Ronda 3: más variedad, mapa que se regenera durante el entrenamiento y hasta 0.30 m/s.
V3 = {**V2B, "vmax": 0.30, "bank": "TRAIN3"}
CONFIGS = dict(v1=V1, v2=V2, v2b=V2B, v3=V3)


def gpu_model(bank, spheres=True, claws=False):
    """Modelo para la GPU: solo pies y tibias chocan con el terreno.

    La tibia (cápsula de 25 cm) abarca más de 50 celdas del heightmap, y MuJoCo Warp descarta
    contactos a partir de ahí. Se la representa con 5 esferas en fila (sin masa) SOLO para el
    terreno; la cápsula original sigue chocando con el resto del robot.
    """
    xml = build_xml(False, hfield=bank.hfield()).replace(' elevation=""', "")
    if spheres:
        r = LEG_R * 1.2
        balls = "".join(f'<geom name="@_b{i}" type="sphere" pos="{x:.3f} 0 0" size="{r}" mass="0" rgba="0 0 0 0" '
                        f'contype="2" conaffinity="2" friction="{F_ALU}"/>'
                        for i, x in enumerate(np.linspace(0.04, TIBIA - FOOT_R - 0.02, 5)))
        for l in LEGS:
            tag = f'<geom name="{l}_foot"'
            assert tag in xml
            xml = xml.replace(tag, balls.replace("@", l) + tag)
    if claws:                       # las pinzas también chocan con el terreno (2 esferas por mandíbula)
        for j in ("armL_jawA", "armL_jawB", "armR_jawA", "armR_jawB"):
            tag = f'<geom name="{j}_g"'
            assert tag in xml
            xml = xml.replace(tag, "".join(
                f'<geom name="{j}_b{i}" type="sphere" pos="{x} 0 0" size="0.012" mass="0" rgba="0 0 0 0" contype="2" '
                f'conaffinity="2" friction="{F_RUBBER}"/>' for i, x in enumerate((0.03, 0.058))) + tag)
    m = mujoco.MjModel.from_xml_string(xml)
    bank.install(m)
    t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    m.geom_contype[t] = m.geom_conaffinity[t] = 2
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        shin = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).endswith("_tibia") and m.geom_contype[g] == 1
        if name.endswith("_foot") or (shin and not spheres):
            m.geom_contype[g] |= 2
            m.geom_conaffinity[g] |= 2
    return m


class CrabEnv:
    def __init__(self, n=2048, bank=None, seed=0, noise=0.005, curriculum=True, fixed=None, spheres=True, dev="cuda:0", claws=None, cfg=V1):
        """fixed=(niveles, columnas): asignación fija de parcelas (para evaluar)."""
        self.n, self.dev, self.noise, self.curriculum = n, dev, noise, curriculum
        wp.set_device(dev)
        self.cfg, self.rew = cfg, cfg["rew"]
        claws = cfg["claws"] if claws is None else claws
        torch.manual_seed(seed)
        self.bank = bank or (Bank(TRAIN3, seed, hard=cfg["hard"], zrange=(-2.0, 2.0)) if cfg.get("bank") else Bank(TRAIN, seed, hard=cfg["hard"]))
        m = gpu_model(self.bank, spheres, claws)
        self.m, d = m, mujoco.MjData(m)
        place_standing(m, d, xy=(0.0, 0.0), ground=1.0)
        q_base, sv = stand_ctrl(), Servos(m)
        if cfg["carry"]:
            from .terrain_walker import carry_targets
            q_base = carry_targets()
            arm = [i for i in sv.j_idx if i >= 18]
            d.qpos[[sv.qadr[list(sv.j_idx).index(i)] for i in arm]] = q_base[arm]
            mujoco.mj_forward(m, d)
        self.sim = GpuSim(m, d, n)
        dd, T = self.sim.dd, wp.to_torch
        self.qpos, self.qvel, self.sens = T(dd.qpos), T(dd.qvel), T(dd.sensordata)
        self.xmat, self.xpos, self.com = T(dd.xmat), T(dd.xpos), T(dd.subtree_com)
        self.bias, self.geom, self.frc, self.warm = T(dd.qfrc_bias), T(dd.geom_xpos), T(dd.actuator_force), T(dd.qacc_warmstart)
        self.q_t, self.qd_t, self.ff = T(self.sim.q_t), T(self.sim.qd_t), T(self.sim.ff)
        self.qadr, self.vadr = (torch.tensor(a[:18], device=self.dev) for a in (sv.qadr, sv.vadr))
        adr = lambda s: int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, s)])
        self.i_touch = torch.tensor([adr(f"{l}_touch") for l in LEGS], device=self.dev)
        self.i_shin = torch.tensor([adr(f"{l}_shin") for l in LEGS], device=self.dev)
        self.i_acc = adr("imu_acc")
        self.foot_g = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_foot") for l in LEGS], device=self.dev)
        R = d.xmat[1].reshape(3, 3)
        self.com0 = torch.tensor(R.T @ (d.subtree_com[1] - d.xpos[1]), dtype=torch.float32, device=self.dev)
        self.bias0 = torch.tensor(d.qfrc_bias, dtype=torch.float32, device=self.dev)
        self.q0 = torch.tensor(d.qpos, dtype=torch.float32, device=self.dev)
        self.w_foot = m.body_mass[1:].sum() * 9.81 / 6
        self.weight = 6 * self.w_foot
        self.q_t[:] = torch.tensor(q_base, dtype=torch.float32, device=self.dev)
        self.H = torch.tensor(self.bank.H, device=self.dev)
        self.F = torch.tensor(self.bank.F, device=self.dev)
        self.walker = BatchWalker(n, self.dev, search_max=cfg["search"])
        self.grid = GRID.to(self.dev)
        z = lambda *s: torch.zeros(n, *s, device=self.dev)
        self.act, self.cmd, self.heading, self.t = z(24), z(3), z(), z().long()
        self.start, self.prev_acc, self.prev_feet, self.prev_on = z(2), z(3), z(6, 3), z(6).bool()
        self.dist = z()
        ncol = len(self.bank.kinds)
        if fixed is not None:
            self.level, self.col = (torch.as_tensor(a, device=self.dev).long() for a in fixed)
        else:
            self.level = torch.randint(0, 3, (n,), device=self.dev)
            self.col = torch.arange(n, device=self.dev) % ncol
        self.ep_s = EP_S
        self.eval_cmd = None            # (velocidad) fija hacia +x para evaluar
        self.reset(torch.arange(n, device=self.dev))
        self.nact, self.nobs = 24, self.obs().shape[1]

    # ------------------------------------------------------------------ terreno
    def height(self, xy, grid=None):
        """Altura bilineal del mapa verdadero en puntos [..., 2]."""
        xy = torch.nan_to_num(xy)       # un robot con simulación inestable (NaN) daba un índice inválido
        H = self.H
        fx = ((xy[..., 0] - self.bank.x0) / RES).clamp(0, self.bank.nx - 1.001)
        fy = ((xy[..., 1] - self.bank.y0) / RES).clamp(0, self.bank.ny - 1.001)
        j, i = fx.long(), fy.long()
        tx, ty = fx - j, fy - i
        return ((1 - tx) * (1 - ty) * H[i, j] + tx * (1 - ty) * H[i, j + 1]
                + (1 - tx) * ty * H[i + 1, j] + tx * ty * H[i + 1, j + 1])

    def new_terrain(self, seed):
        """Regenera TODAS las parcelas (mismos tipos y niveles, formas nuevas) y reinicia a los robots."""
        b = Bank(self.bank.kinds, seed, hard=self.cfg["hard"], zrange=self.bank.zrange)
        h = self.sim.mm.hfield_data
        h.assign(b.normalized().reshape(h.shape))
        self.bank = b
        self.H.copy_(torch.as_tensor(b.H, device=self.dev))
        self.F.copy_(torch.as_tensor(b.F, device=self.dev))
        self.reset(torch.arange(self.n, device=self.dev))

    def in_trench(self, xy):
        xy = torch.nan_to_num(xy)
        j = ((xy[..., 0] - self.bank.x0) / RES).round().long().clamp(0, self.bank.nx - 1)
        i = ((xy[..., 1] - self.bank.y0) / RES).round().long().clamp(0, self.bank.ny - 1)
        return self.F[i, j]

    # ------------------------------------------------------------------ reinicio
    def reset(self, ids):
        k = len(ids)
        if k == 0:
            return
        r = lambda *s: torch.rand(k, *s, device=self.dev)
        cx, cy = self.bank.center(self.level[ids].cpu().numpy(), self.col[ids].cpu().numpy())
        xy = torch.tensor(np.stack([cx, cy], 1), dtype=torch.float32, device=self.dev) + (r(2) - 0.5) * 0.1
        yaw = (r() * 2 - 1) * np.pi
        sp = 0.05 + (self.cfg.get("vmax", 0.20) - 0.05) * r()
        ang = torch.where(r() < 0.6, 0.0, (r() * 2 - 1) * np.pi)          # 60 % de frente; resto, cualquier lado
        if self.eval_cmd is not None:
            sp, ang = torch.full_like(sp, self.eval_cmd), torch.zeros_like(ang)
        self.cmd[ids] = torch.stack([sp * torch.cos(ang), sp * torch.sin(ang), torch.zeros_like(sp)], 1)
        self.heading[ids] = yaw
        q = self.q0.repeat(k, 1)
        q[:, :2] = xy
        q[:, 2] = self.height(xy) + stand_height() + 0.002
        q[:, 3:7] = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], 1)
        self.qpos[ids], self.qvel[ids], self.warm[ids] = q, 0.0, 0.0
        # Las cantidades derivadas (matrices, sensores) son del estado viejo hasta el próximo paso:
        # se escriben a mano las del robot de pie, que es como arranca.
        c, s, o = torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)
        R = torch.stack([c, -s, o, s, c, o, o, o, o + 1], 1).reshape(k, 3, 3)
        self.xmat[ids, 1] = R.reshape(self.xmat[ids, 1].shape)
        self.xpos[ids, 1] = q[:, :3]
        self.com[ids, 1] = q[:, :3] + (R @ self.com0)
        self.bias[ids] = self.bias0
        s_ = self.sens[ids]
        s_[:, self.i_touch] = self.w_foot
        s_[:, self.i_shin] = 0.0
        s_[:, self.i_acc:self.i_acc + 3] = torch.tensor([0, 0, 9.81], device=self.dev)
        self.sens[ids] = s_
        self.walker.reset(ids, self.com0.repeat(k, 1))
        self.act[ids], self.t[ids], self.dist[ids] = 0.0, 0, 0.0
        self.start[ids] = xy
        self.prev_acc[ids] = s_[:, self.i_acc:self.i_acc + 3]
        p = self.walker.kin.fk(q[:, self.qadr].reshape(k, 6, 3))
        g = self.geom[ids]
        g[:, self.foot_g] = q[:, None, :3] + torch.einsum("nij,nkj->nki", R, p)
        self.geom[ids] = g
        self.prev_feet[ids], self.prev_on[ids] = g[:, self.foot_g], True

    # ------------------------------------------------------------------ estado
    def _R(self):
        return self.xmat[:, 1].reshape(self.n, 3, 3)

    def _yaw_cmd(self, R):
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        e = (self.heading - yaw + np.pi) % (2 * np.pi) - np.pi
        c = self.cmd.clone()
        c[:, 2] = e.clamp(-0.3, 0.3)
        return c

    def obs(self):
        R, w = self._R(), self.walker
        c = self._yaw_cmd(R)
        q = self.qpos[:, self.qadr]
        vb = torch.einsum("nji,nj->ni", R, self.qvel[:, :3])
        # Alturas alrededor del próximo apoyo nominal de cada pata, relativas al torso.
        ts = (w.beta * 0.4 / (1 - w.beta))[:, None, None]
        tgt = w.p_nom + w._body_v(w.p_nom, c) * ts / 2
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        cy, sy = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
        P = tgt[:, :, None, :2] + self.grid                                  # [N, 6, 25, 2]
        xy = torch.stack([cy * P[..., 0] - sy * P[..., 1], sy * P[..., 0] + cy * P[..., 1]], -1) + self.qpos[:, None, None, :2]
        hs = self.height(xy) - self.qpos[:, 2, None, None] + 0.21
        if self.noise > 0:
            hs = hs + self.noise * torch.randn_like(hs)
        ph = 2 * np.pi * w.phi
        touch = self.sens[:, self.i_touch]
        return torch.cat([
            -R[:, 2], self.qvel[:, 3:6] * 0.5, vb * 4, c * 5, q, self.qvel[:, self.vadr] * 0.1,
            torch.sin(ph), torch.cos(ph), w.in_swing.float(), w.beta[:, None], (touch / self.w_foot).clamp(0, 4) * 0.5,
            (w.foot - w.p_nom).reshape(self.n, 18) * 8, self.act, (hs * 8).clamp(-3, 3).reshape(self.n, 150)], 1)

    # ------------------------------------------------------------------ paso (50 Hz)
    def step(self, a):
        a = a.clamp(-1, 1)
        A = a.reshape(self.n, 6, 4)
        jerk = torch.zeros(self.n, device=self.dev)
        impact, slip, power = (torch.zeros(self.n, device=self.dev) for _ in range(3))
        d_foot = torch.zeros(self.n, 6, 3, device=self.dev)
        prevA = self.act.reshape(self.n, 6, 4)
        for sub in range(2):                                   # 2 ciclos de control de 10 ms
            R = self._R()
            u = prevA + (A - prevA) * (sub + 1) / 2            # interpolar la acción: sin escalones
            d_foot[..., 2] = u[..., 3] * self.cfg["dz"]
            com = torch.einsum("nji,nj->ni", R, self.com[:, 1] - self.xpos[:, 1])
            q, qd, ff = self.walker.control(
                self._yaw_cmd(R), self.sens[:, self.i_touch], R, com,
                self.qpos[:, self.qadr].reshape(self.n, 6, 3), self.bias[:, self.vadr].reshape(self.n, 6, 3),
                d_land=u[..., :2] * self.cfg["land"], d_lift=(u[..., 2] * self.cfg["lift"]).clamp(min=-0.02), d_foot=d_foot)
            self.q_t[:, :18], self.qd_t[:, :18], self.ff[:, :18] = q, qd, ff
            if self.dev != "cpu":
                wp.synchronize()
            self.sim.step(5)
            if self.dev != "cpu":
                wp.synchronize()
            acc = self.sens[:, self.i_acc:self.i_acc + 3]
            touch, feet = self.sens[:, self.i_touch], self.geom[:, self.foot_g]
            on = touch > 3.0
            jerk += (acc - self.prev_acc).norm(dim=1) / 0.01 / 2
            slip += ((feet - self.prev_feet)[..., :2].norm(dim=-1) * (on & self.prev_on)).sum(1) / 0.01 / 2
            impact += ((touch / self.w_foot - 2.5).clamp(min=0) * (on & ~self.prev_on)).sum(1)
            power += (self.frc[:, :18] * self.qvel[:, self.vadr]).abs().sum(1) / 2
            self.prev_acc, self.prev_feet, self.prev_on = acc.clone(), feet.clone(), on
        R = self._R()
        c = self._yaw_cmd(R)
        vb = torch.einsum("nji,nj->ni", R, self.qvel[:, :3])
        sp = self.cmd[:, :2].norm(dim=1).clamp_min(1e-3)
        prog = (vb[:, :2] * self.cmd[:, :2]).sum(1) / sp
        self.dist += prog * 0.02
        ground = self.height(self.qpos[:, :2])
        bad = ~torch.isfinite(self.qpos).all(1)
        fell = (R[:, 2, 2] < 0.6) | (self.qpos[:, 2] < ground + 0.07) | bad
        trench = (self.in_trench(feet[..., :2]) & on).sum(1).float()
        shin = (self.sens[:, self.i_shin] > 1.0).sum(1).float()
        terms = dict(
            track=torch.exp(-((vb[:, :2] - self.cmd[:, :2]) ** 2).sum(1) / 0.004),
            yaw=torch.exp(-(self.qvel[:, 5] - c[:, 2]) ** 2 / 0.05),
            progress=(prog / sp).clamp(-1, 1), act_rate=((a - self.act) ** 2).sum(1), act=(a ** 2).sum(1),
            jerk=jerk.clamp(max=600), ang=(self.qvel[:, 3:5] ** 2).sum(1).clamp(max=10), vz=(self.qvel[:, 2] ** 2).clamp(max=1),
            impact=impact.clamp(max=10), slip=slip.clamp(max=1), power=power.clamp(max=100), trench=trench, shin=shin,
            fall=fell.float())
        terms = {k: torch.nan_to_num(v, 0.0, 0.0, 0.0) for k, v in terms.items()}
        rew = torch.nan_to_num(sum(self.rew[k] * v for k, v in terms.items()))
        self.act = a.clone()
        self.t += 1
        # Salir del mapa no es una caída: se da por terminado el episodio.
        out = (self.qpos[:, 0].abs() > -self.bank.x0 - 0.6) | (self.qpos[:, 1].abs() > -self.bank.y0 - 0.6)
        timeout = (self.t >= int(self.ep_s / 0.02)) | out
        done = fell | timeout
        ratio = self.dist / (sp * self.t * 0.02)                       # fracción del recorrido pedido
        info = dict(terms=terms, fell=fell, timeout=timeout & ~fell, ratio=ratio, level=self.level.clone(),
                    col=self.col, trench=trench, jerk=jerk, impact=impact, slip=slip, power=power, dist=self.dist.clone())
        ids = done.nonzero()[:, 0]
        if len(ids):
            if self.curriculum:
                up = ids[(~fell & (ratio > 0.8))[ids]]
                dn = ids[(fell | (ratio < 0.5))[ids]]
                self.level[up] += 1
                self.level[dn] -= 1
                over = self.level >= LEVELS                              # superó el último: nivel al azar
                self.level[over] = torch.randint(0, LEVELS, (int(over.sum()),), device=self.dev)
                self.level.clamp_(0, LEVELS - 1)
            self.reset(ids)
        return self.obs(), rew, done, info
