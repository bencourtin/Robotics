"""PPO en PyTorch para el residual del cangrejo (todo en GPU, sin copiar datos a la CPU).

Uso (abre además TensorBoard en runs/crab_gpu):
    PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.gpu_ppo --name residual1 --steps 60e6
"""
import argparse
import os
import time

import torch
import torch.nn as nn


class Norm(nn.Module):
    """Normaliza cada observación con su media y desviación acumuladas (mezclan ángulos, alturas...)."""

    def __init__(self, n, clip=5.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, c = x.mean(0), x.var(0), x.shape[0]
        d, tot = m - self.mean, self.count + c
        self.var = (self.var * self.count + v * c + d**2 * self.count * c / tot) / tot
        self.mean = self.mean + d * c / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-2)).clamp(-self.clip, self.clip)


def mlp(i, o, h=(512, 256, 128), act="ELU"):
    L = []
    for k in h:
        L += [nn.Linear(i, k), getattr(nn, act)()]
        i = k
    return nn.Sequential(*L, nn.Linear(i, o))


class Policy(nn.Module):
    """nobs_v: tamaño de la observación PRIVILEGIADA del crítico (cosas que el robot real no puede medir, como la
    fricción). El crítico solo se usa al entrenar, así que puede verlas. None = ve lo mismo que la política."""

    def __init__(self, nobs, nact, std=0.25, nobs_v=None, h=(512, 256, 128), hv=None, act="ELU", clip=5.0):
        super().__init__()
        self.norm, self.pi, self.v = Norm(nobs, clip), mlp(nobs, nact, h, act), mlp(nobs_v or nobs, 1, hv or h, act)
        self.norm_v = Norm(nobs_v, clip) if nobs_v else None
        # Última capa casi a cero: la política EMPIEZA siendo el clásico determinista.
        nn.init.normal_(self.pi[-1].weight, std=1e-3)
        nn.init.zeros_(self.pi[-1].bias)
        self.log_std = nn.Parameter(torch.full((nact,), float(torch.log(torch.tensor(std)))))

    def dist(self, o):
        return torch.distributions.Normal(self.pi(self.norm(o)), self.log_std.clamp(-3.5, 0).exp())

    def value(self, o):
        return self.v((self.norm_v or self.norm)(o))[:, 0]

    @torch.no_grad()
    def act(self, o):
        return self.pi(self.norm(o))


ACT_OBS = slice(-150 - 24, -150)          # la acción anterior dentro de la observación


def rescale(sd, old, new):
    """Adapta una política a otro rango de acción para que al empezar haga LO MISMO que antes:
    si ahora la unidad vale más metros, la red debe pedir menos unidades."""
    r = torch.tensor([old["land"] / new["land"]] * 2 + [old["lift"] / new["lift"], old["dz"] / new["dz"]])
    r = r.repeat(6).to(sd["log_std"].device)
    sd = {k: v.clone() for k, v in sd.items()}
    sd["pi.6.weight"] *= r[:, None]
    sd["pi.6.bias"] *= r
    sd["norm.mean"][ACT_OBS] *= r                 # la acción anterior también cambia de unidades
    sd["norm.var"][ACT_OBS] *= r**2
    sd["log_std"] = (sd["log_std"] + r.log()).clamp_min(-2.3)      # ruido mínimo 0.1 para volver a explorar
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="residual1")
    ap.add_argument("--steps", type=float, default=60e6)
    ap.add_argument("--envs", type=int, default=0, help="0 = lo normal del entorno (2048; v24: 4096)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", default=None, help="empezar desde otra política (se reescala al nuevo rango de acción)")
    ap.add_argument("--cfg", default="v2")
    a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    print("Preparando la simulación en la GPU...", flush=True)
    v24 = a.cfg == "v24"
    a.envs = a.envs or (4096 if v24 else 2048)
    if v24:                                                         # hexápodo v24: MJX, en .venv-v24
        from .v24_env import RESORTEO, V24, V24Env, save_extra
        cfg, V1 = V24, V24
        env = V24Env(a.envs, seed=a.seed)
        a.load and print("(mismo rango de acción: no se reescala)")
    else:                                                           # cangrejo: MuJoCo Warp, en .venv-gpu
        import warp as wp
        wp.config.quiet = True
        from .gpu_env import CONFIGS, V1
        from .gpu_env import CrabEnv
        if a.cfg == "jump":
            from .jump_env import JUMP, JumpEnv
            CONFIGS["jump"], CrabEnv = JUMP, JumpEnv
        cfg = CONFIGS[a.cfg]
        env = CrabEnv(a.envs, seed=a.seed, cfg=cfg)
        env.t[:] = torch.randint(0, 900, (a.envs,), device="cuda")      # desincronizar los episodios
        env.dist[:] = env.cmd[:, :2].norm(dim=1) * env.t * 0.02          # (como si hubieran avanzado lo pedido)
    # v24 entrega sus premios ya multiplicados por su peso.
    REW = dict.fromkeys(cfg["rew"], 1.0) if v24 else cfg["rew"]
    pol = Policy(env.nobs, env.nact, std=cfg.get("std", 0.25), nobs_v=getattr(env, "nobs_v", None), **cfg.get("net", {})).cuda()
    if a.load:
        ck = torch.load(a.load)
        pol.load_state_dict(ck["policy"] if v24 else rescale(ck["policy"], ck.get("cfg", V1), cfg))
        print(f"Partiendo de {a.load} ({ck['step']/1e6:.0f}M pasos)")
    hp = dict(lr=3e-4, H=24, gam=0.99, lam=0.95, ent=0.002, clip=0.2, scale=0.1, epochs=5, mb=4) | cfg.get("ppo", {})
    lr, H, gam, lam = hp["lr"], hp["H"], hp["gam"], hp["lam"]
    see = env.priv if v24 else lambda: o                            # lo que ve el crítico
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    tb = SummaryWriter(f"runs/crab_gpu/{a.name}")
    out = f"checkpoints/crab/{a.name}"
    os.makedirs(out, exist_ok=True)
    N, iters = a.envs, int(a.steps / (a.envs * H))
    o, t0 = env.obs(), time.time()
    ov = see()
    pol.norm.update(o)
    if v24:
        pol.norm_v.update(ov)
    print(f"Entrenando '{a.name}': {iters} iteraciones de {N*H:,} pasos | {env.nobs} observaciones, {env.nact} acciones\n", flush=True)
    for it in range(iters):
        if cfg.get("bank") and it and it % 120 == 0:                # mapa nuevo cada ~6M de pasos
            env.new_terrain(1 + a.seed + it)
            env.t[:] = torch.randint(0, 900, (N,), device="cuda")
            env.dist[:] = env.cmd[:, :2].norm(dim=1) * env.t * 0.02
            o = env.obs()
            ov = o
            print("        (terrenos regenerados)", flush=True)
        if v24 and it and it * N * H // RESORTEO != (it - 1) * N * H // RESORTEO:
            env.reset_all()
            o, ov = env.obs(), env.priv()
            print("        (robots sorteados de nuevo)", flush=True)
        B = {k: [] for k in ("o", "ov", "a", "lp", "mu", "v", "r", "d")}
        terms, extra, ep = {}, {}, dict(n=0, ok=0, fell=0)
        with torch.no_grad():
            for _ in range(H):
                D = pol.dist(o)
                act, v = D.sample(), pol.value(ov)
                o2, r, d, info = env.step(act)
                # Fin por tiempo no es un fracaso: se añade el valor estimado de lo que seguiría.
                r = r * hp["scale"] + gam * v * info["timeout"]
                for k, x in zip(B, (o, ov, act, D.log_prob(act).sum(1), D.mean, v, r, d.float())):
                    B[k].append(x)
                for k, x in info.get("extra", {}).items():
                    extra[k] = extra.get(k, 0) + x.mean() / H
                for k, x in info["terms"].items():
                    terms[k] = terms.get(k, 0) + x.mean() / H * REW[k]
                ep["n"] += d.sum()
                ep["ok"] += (d & ~info["fell"] & (info["ratio"] > 0.8)).sum()
                ep["fell"] += info["fell"].sum()
                o = o2
                ov = see()
            last = pol.value(ov)
        B = {k: torch.stack(x) for k, x in B.items()}
        adv, g = torch.zeros_like(B["r"]), 0
        for t in reversed(range(H)):                                # GAE
            nv = last if t == H - 1 else B["v"][t + 1]
            g = B["r"][t] + gam * nv * (1 - B["d"][t]) - B["v"][t] + gam * lam * (1 - B["d"][t]) * g
            adv[t] = g
        ret = adv + B["v"]
        F = {k: B[k].flatten(0, 1) for k in ("o", "ov", "a", "lp", "mu", "v")}
        F["adv"], F["ret"] = adv.flatten(), ret.flatten()
        F["adv"] = (F["adv"] - F["adv"].mean()) / (F["adv"].std() + 1e-8)
        std0 = pol.log_std.detach().clamp(-3.5, 0).exp().clone()
        kls = []
        for _ in range(hp["epochs"]):
            for idx in torch.randperm(N * H, device="cuda").chunk(hp["mb"]):
                b = {k: x[idx] for k, x in F.items()}
                D = pol.dist(b["o"])
                ratio = (D.log_prob(b["a"]).sum(1) - b["lp"]).exp()
                pl = -torch.min(ratio * b["adv"], ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * b["adv"]).mean()
                v = pol.value(b["ov"])
                vc = b["v"] + (v - b["v"]).clamp(-0.2, 0.2)
                vl = torch.max((v - b["ret"]) ** 2, (vc - b["ret"]) ** 2).mean()
                loss = pl + vl - hp["ent"] * D.entropy().sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kls.append((torch.log(D.stddev[0] / std0) + (std0**2 + (b["mu"] - D.mean) ** 2)
                                / (2 * D.stddev[0]**2) - 0.5).sum(1).mean())
        kl = torch.stack(kls).mean().item()                         # ritmo de aprendizaje adaptativo
        lr = max(lr / 1.5, 1e-5) if kl > 0.02 else min(lr * 1.5, 1e-3) if kl < 0.005 else lr
        for gr in opt.param_groups:
            gr["lr"] = lr
        pol.norm.update(F["o"])
        if v24:
            pol.norm_v.update(F["ov"])
        n, step = max(int(ep["n"]), 1), (it + 1) * N * H
        kinds = [] if v24 else env.bank.kinds
        lev = [env.level[env.col == c].float().mean().item() for c in range(len(kinds))]
        stat = {"recompensa": sum(terms.values()).item(), "nivel_medio": 0.0 if v24 else env.level.float().mean().item(),
                "exito": int(ep["ok"]) / n, "caidas": int(ep["fell"]) / n, "kl": kl, "lr": lr, "std": std0.mean().item(),
                "correccion_media": F["mu"].abs().mean().item(), **{k: x.item() for k, x in extra.items()}}
        for k, x in stat.items():
            tb.add_scalar("general/" + k, x, step)
        for k, x in terms.items():
            tb.add_scalar("recompensa/" + k, x.item(), step)
        for c, k in enumerate(kinds):
            tb.add_scalar(f"nivel/{c}_{k}", lev[c], step)
        if it % 10 == 0 or it == iters - 1:
            el = time.time() - t0
            print(f"[{100*(it+1)/iters:5.1f}%] {step/1e6:6.1f}M pasos {step/el:7,.0f}/s faltan {el/(it+1)*(iters-it-1)/60:4.0f} min"
                  f" | recompensa {stat['recompensa']:.3f} | nivel {stat['nivel_medio']:.2f}/9 | éxito {100*stat['exito']:3.0f}% caídas {100*stat['caidas']:3.0f}%"
                  f" | corrección {stat['correccion_media']:.3f}" + "".join(f" | {k} {x.item():.1f}" for k, x in extra.items()), flush=True)
            if it % 50 == 0 and kinds:
                print("        nivel por terreno: " + "  ".join(f"{k} {x:.1f}" for k, x in zip(kinds, lev)), flush=True)
        every = 15 if v24 else 100                                  # ~5M pasos en ambos casos
        if it % every == every - 1 or it == iters - 1:
            if v24:
                save_extra(pol, out)
            torch.save(dict(policy=pol.state_dict(), nobs=env.nobs, nact=env.nact, step=step, cfg=cfg), f"{out}/last.pt")
            if it % (4 * every) == 4 * every - 1:
                torch.save(dict(policy=pol.state_dict(), nobs=env.nobs, nact=env.nact, step=step, cfg=cfg), f"{out}/{step//10**6}M.pt")
    print("\nEntrenamiento terminado. Política en", f"{out}/last.pt")


if __name__ == "__main__":
    main()
