"""Hexápodo v24 en MJX: seguir una orden de velocidad, resistir empujes y pendientes. Interfaz de Brax."""
import pathlib
import jax, jax.numpy as jp, numpy as np, mujoco
from mujoco import mjx
from brax.envs.base import Env, State
import config as C, control as K

AQUI = pathlib.Path(__file__).parent


def girar_inv(q, v):
    """Vector del mundo a ejes del torso."""
    w, u = q[0], -q[1:]
    return v + 2 * jp.cross(u, jp.cross(u, v) + w * v)


class Hexapodo(Env):
    def __init__(self, azar=True, empujes=True):
        self.m = mujoco.MjModel.from_xml_path(str(AQUI / "robot" / "escena_mjx.xml"))
        self.mx = mjx.put_model(self.m, impl="jax")
        self.azar, self.empujes = azar, empujes
        self.sub = round(C.DT / self.m.opt.timestep)
        self.torso = self.m.body("torso").id
        self.pies = np.array([self.m.site(p + "_foot").id for p in ("FL", "ML", "RL", "FR", "MR", "RR")])
        self.goma = np.array([self.m.geom(p + "_foot").id for p in ("FL", "ML", "RL", "FR", "MR", "RR")])
        self.piso = self.m.geom("floor").id
        self.gyro = self.m.sensor("gyro").adr[0]
        k = self.m.key("walk"); self.q0 = jp.array(k.qpos); self.z0 = float(k.qpos[2])

    # --- aleatorización: cada robot simulado tiene la suya
    def _sortear(self, rng):
        r = jax.random.split(rng, 11); A = C.AZAR
        u = lambda i, lim, n=(): jax.random.uniform(r[i], n, minval=lim[0], maxval=lim[1])
        if not self.azar:
            return dict(masa=jp.ones(()), com=jp.zeros(3), kp=jp.ones(18), damping=jp.ones(()), fl=jp.ones(()), arm=jp.ones(()), mu=jp.array(.8),
                        g=jp.array([0., 0., -9.81]), cero=jp.zeros(18), retardo=jp.array(5))
        t, d = u(7, (0., A["pendiente"])), u(8, (-np.pi, np.pi))
        return dict(masa=u(0, A["masa"]), com=u(1, (-A["com"], A["com"]), (3,)), kp=u(2, A["kp"]) * u(3, (.95, 1.05), (18,)), damping=u(4, A["damping"]),
                    fl=u(5, A["frictionloss"]), arm=u(6, A["armature"]), mu=u(9, A["friccion"]),
                    g=9.81 * jp.array([jp.sin(t) * jp.cos(d), jp.sin(t) * jp.sin(d), -jp.cos(t)]),
                    cero=u(10, (-A["cero"], A["cero"]), (18,)), retardo=jax.random.randint(jax.random.fold_in(r[10], 1), (), A["retardo"][0], A["retardo"][1] + 1))

    def _modelo(self, z):
        m, b = self.mx, self.torso
        kp = m.actuator_gainprm[:, 0] * z["kp"]
        return m.tree_replace({
            "body_mass": m.body_mass.at[b].mul(z["masa"]), "body_inertia": m.body_inertia.at[b].mul(z["masa"]), "body_ipos": m.body_ipos.at[b].add(z["com"]),
            "actuator_gainprm": m.actuator_gainprm.at[:, 0].set(kp), "actuator_biasprm": m.actuator_biasprm.at[:, 1].set(-kp),
            "dof_damping": m.dof_damping * z["damping"], "dof_frictionloss": m.dof_frictionloss * z["fl"], "dof_armature": m.dof_armature * z["arm"],
            "geom_friction": m.geom_friction.at[self.goma, 0].set(z["mu"]), "opt.gravity": z["g"]})

    def _orden(self, rng):
        a, b = jax.random.split(rng)
        v = jax.random.uniform(a, (3,), minval=-1., maxval=1.) * jp.array([C.VX, C.VY, C.WZ])
        return jp.where(jax.random.uniform(b) < C.P_QUIETO, jp.zeros(3), v)

    def _obs(self, d, info, rng):
        z = info["azar"]; n = jax.random.split(rng, 4); s = C.RUIDO if self.azar else dict.fromkeys(C.RUIDO, 0.)
        ruido = lambda i, k, f: s[k] * jax.random.uniform(n[i], (f,), minval=-1., maxval=1.)
        q, dq = d.qpos[7:] - z["cero"], d.qvel[6:]; gyro = d.sensordata[self.gyro:self.gyro + 3]
        grav = girar_inv(d.qpos[3:7], z["g"] / 9.81)
        args = lambda e: (gyro + e * ruido(0, "gyro", 3), grav + e * ruido(1, "grav", 3), info["orden"], q + e * ruido(2, "q", 18), dq + e * ruido(3, "dq", 18), info["accion"], info["fase"], info["amp"])
        v = girar_inv(d.qpos[3:7], d.qvel[:3])
        extra = jp.concatenate([v * 10, jp.array([d.qpos[2] - self.z0]) * 20, d.site_xpos[self.pies, 2] * 20, d.actuator_force / C.NOMINAL, info["empuje"] / 20,
                                jp.array([z["masa"], z["damping"], z["fl"], z["arm"], z["mu"], z["retardo"] / 10.]), z["kp"], z["cero"] * 20, z["g"][:2] / 2])
        return K.observar(jp, *args(1.)), jp.concatenate([K.observar(jp, *args(0.)), extra])

    def reset(self, rng):
        r = jax.random.split(rng, 6); z = self._sortear(r[0])
        q = self.q0.at[7:].add(z["cero"])
        a = jax.random.uniform(r[1], (), minval=-np.pi, maxval=np.pi)
        q = q.at[3:7].set(jp.array([jp.cos(a / 2), 0., 0., jp.sin(a / 2)]))
        dato = mjx.make_data(self.m, impl="jax").replace(qpos=q, ctrl=jp.array(K.BASE)); dato = mjx.forward(self._modelo(z), dato)
        info = dict(rng=r[2], azar=z, orden=self._orden(r[3]), accion=jp.zeros(18), fase=jp.zeros(()), amp=jp.zeros(()), ctrl=jp.tile(jp.array(K.BASE), (3, 1)),
                    empuje=jp.zeros(2), n=jax.random.randint(r[4], (), 0, 200), aire=jp.zeros(6))
        o, priv = self._obs(dato, info, r[5]); info["hist"] = jp.tile(o, (C.HIST, 1))
        met = {k: jp.zeros(()) for k in list(C.RECOMPENSAS) + ["error_v", "caida"]}
        return State(dato, dict(state=info["hist"].reshape(-1), privileged_state=priv), jp.zeros(()), jp.zeros(()), met, info)

    def step(self, state, accion):
        info, d0 = dict(state.info), state.pipeline_state; z = info["azar"]
        # Tras una caída, Brax repone la física pero no `info`: se limpia aquí la memoria del episodio
        nuevo = (info["steps"] == 0) if "steps" in info else jp.zeros((), bool)
        limpia = lambda x, v: jp.where(nuevo, v, x)
        previa = limpia(info["accion"], jp.zeros(18)); fase, amp = limpia(info["fase"], 0.), limpia(info["amp"], 0.)
        ctrl = limpia(info["ctrl"], jp.tile(jp.array(K.BASE), (3, 1))); hist = limpia(info["hist"], state.obs["state"].reshape(C.HIST, -1)); aire = limpia(info["aire"], jp.zeros(6))
        rng, r1, r2, r3, r4 = jax.random.split(info["rng"], 5); n = info["n"] + 1
        orden = jp.where(n % C.CAMBIO_ORDEN == 0, self._orden(r1), info["orden"])
        f = jax.random.uniform(r2, (), maxval=C.EMPUJE); a = jax.random.uniform(r3, (), maxval=2 * np.pi)
        empuje = jp.where(n % C.EMPUJE_CADA == 0, f * jp.array([jp.cos(a), jp.sin(a)]), jp.where(n % C.EMPUJE_CADA < 10, info["empuje"], 0.)) * self.empujes

        accion = jp.clip(accion, -1., 1.); fase, amp = K.avanzar_fase(jp, fase, amp, orden)
        ctrl = jp.vstack([K.objetivo(jp, K.referencia(jp, fase, amp, orden), accion), ctrl[:-1]])
        m = self._modelo(z); d = d0.replace(xfrc_applied=d0.xfrc_applied.at[self.torso, :2].set(empuje))

        def sub(d, i):
            k = jp.where(i >= z["retardo"], 0, jp.where(i >= z["retardo"] - self.sub, 1, 2))   # orden que ya llegó al servo
            d = mjx.step(m, d.replace(ctrl=ctrl[k] + z["cero"])); return d, d.actuator_force - m.dof_damping[6:] * d.qvel[6:]      # torque que llega a la pata
        d, tau = jax.lax.scan(sub, d, jp.arange(self.sub))

        info.update(rng=rng, orden=orden, accion=accion, fase=fase, amp=amp, ctrl=ctrl, empuje=empuje, n=n)
        q4 = d.qpos[3:7]; v, w = girar_inv(q4, (d.qpos[:3] - d0.qpos[:3]) / C.DT), d.sensordata[self.gyro:self.gyro + 3]
        normal = girar_inv(q4, jp.array([0., 0., 1.])); p1, p0 = d.site_xpos[self.pies], d0.site_xpos[self.pies]
        vp = (p1 - p0) / C.DT; toca = p1[:, 2] < .0155; q = d.qpos[7:].reshape(6, 3)[:, 0] / np.radians(18)
        junta = jp.array([q[0] - q[1], q[1] - q[2], q[4] - q[3], q[5] - q[4]])                  # +2 = giradas del todo una hacia la otra
        cayo = (normal[2] < .5) | (d.qpos[2] < .06) | jp.any(jp.isnan(d.qpos))
        T = dict(
            vel=jp.exp(-jp.sum((v[:2] - orden[:2]) ** 2) / C.SIGMA_V), giro=jp.exp(-(w[2] - orden[2]) ** 2 / C.SIGMA_W), vivo=jp.ones(()),
            nivel=jp.sum(normal[:2] ** 2), altura=(d.qpos[2] - self.z0) ** 2, vz=v[2] ** 2, balanceo=jp.sum(w[:2] ** 2),
            accion=jp.sum(accion ** 2), cambio=jp.sum((accion - previa) ** 2),
            exceso=jp.sum(jp.maximum(jp.abs(tau) / C.NOMINAL - 1, 0.) ** 2) / self.sub, potencia=jp.sum(jp.abs(tau[-1] * d.qvel[6:])),
            impacto=jp.sum(toca * (aire > 0) * vp[:, 2] ** 2), resbala=jp.sum(toca * (aire == 0) * jp.sum(vp[:, :2] ** 2, 1)),
            vecinas=jp.sum(jp.maximum(junta - 1.6, 0.)))
        info["aire"] = jp.where(toca, 0., aire + C.DT)
        T = {k: C.RECOMPENSAS[k] * jp.nan_to_num(x) for k, x in T.items()}
        premio = jp.clip(sum(T.values()) * C.DT, -1., 1.) + cayo * C.CAIDA * C.DT
        o, priv = self._obs(d, info, r4); info["hist"] = jp.vstack([o, hist[:-1]])
        d = jax.tree.map(lambda x, y: jp.where(jp.any(jp.isnan(d.qpos)), y, x), d, d0)
        obs = jax.tree.map(jp.nan_to_num, dict(state=info["hist"].reshape(-1), privileged_state=priv))
        met = {**state.metrics, **T, "error_v": jp.linalg.norm(v[:2] - orden[:2]), "caida": cayo.astype(float)}
        return state.replace(pipeline_state=d, obs=obs, reward=premio, done=cayo.astype(float), metrics=met, info=info)

    @property
    def observation_size(self): return dict(state=C.HIST * K.OBS, privileged_state=K.OBS + 3 + 1 + 6 + 18 + 2 + 6 + 18 + 18 + 2)
    @property
    def action_size(self): return 18
    @property
    def backend(self): return "mjx"
