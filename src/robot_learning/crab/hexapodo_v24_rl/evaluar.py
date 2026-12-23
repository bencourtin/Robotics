"""Prueba una política en MuJoCo normal (otro motor que el de entrenamiento) contra la marcha de referencia.
   python evaluar.py salida/politica.npz          tabla comparativa
   python evaluar.py salida/politica.npz --ver    visor (sin archivo, muestra solo la referencia)
"""
import argparse, pathlib, time
import numpy as np, mujoco
import config as C, control as K

AQUI = pathlib.Path(__file__).parent


def modelo(bloques=0., semilla=1):
    s = mujoco.MjSpec.from_file(str(AQUI / "robot" / "escena.xml"))
    if bloques:
        r = np.random.default_rng(semilla)
        for x in np.arange(.30, 1.6, .06):
            for y in np.arange(-.36, .37, .06):
                h = r.uniform(.002, bloques) / 2
                s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, h], size=[.03, .03, h], contype=1, conaffinity=1, rgba=[.6, .55, .5, 1])
    return s.compile()


class Robot:
    """Une política y simulador con la latencia y el ruido del robot real."""
    def __init__(self, m, npz=None, retardo=.02, semilla=0):
        self.m, self.d, self.pol = m, mujoco.MjData(m), K.PoliticaNumpy(npz); self.n = round(C.DT / m.opt.timestep); self.r = np.random.default_rng(semilla)
        self.cola = [K.BASE.copy()] * (round(retardo / m.opt.timestep) + 1); self.torso = m.body("torso").id
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("walk").id); mujoco.mj_forward(m, self.d)

    def paso(self, orden, fuerza=(0., 0.)):
        d, R, u = self.d, C.RUIDO, lambda k, f: C.RUIDO[k] * self.r.uniform(-1, 1, f)
        X = d.xmat[self.torso].reshape(3, 3); g = self.m.opt.gravity / np.linalg.norm(self.m.opt.gravity)
        c = self.pol.paso(d.sensor("gyro").data + u("gyro", 3), X.T @ g + u("grav", 3), orden, d.qpos[7:] + u("q", 18), d.qvel[6:] + u("dq", 18))
        tau = 0.; d.xfrc_applied[self.torso, :2] = fuerza
        for _ in range(self.n):
            self.cola.append(c); d.ctrl[:] = self.cola.pop(0); mujoco.mj_step(self.m, d); tau = np.maximum(tau, np.abs(d.actuator_force - self.m.dof_damping[6:].ravel() * d.qvel[6:]))
        X = d.xmat[self.torso].reshape(3, 3); return X, tau

    def prueba(self, orden=(.06, 0., 0.), T=8., empuje=(0., 0.)):
        inc, Q, giro = 0., [], 0.; x0 = None
        for i in range(int(T / C.DT)):
            t = i * C.DT; X, tau = self.paso(orden, empuje if 4 <= t < 4.2 else (0., 0.)); Q.append(tau); inc = max(inc, np.degrees(np.arccos(np.clip(X[2, 2], -1, 1))))
            w = self.d.sensor("gyro").data[2]; giro += w * C.DT * (t >= 2)
            if t >= 2 and x0 is None: x0 = self.d.qpos[:2].copy(); eje = X[:2, :2] @ np.array(orden[:2])
            if X[2, 2] < .5 or self.d.qpos[2] < .06: return dict(cae=True, inc=inc, v=0., fem=np.nan)
        return dict(cae=False, inc=inc, v=(self.d.qpos[:2] - x0) @ eje / max(np.linalg.norm(eje), 1e-9) / (T - 2) * 1000 if any(orden[:2]) else np.degrees(giro) / (T - 2), fem=float(np.percentile(np.max(np.array(Q)[:, 1::3], 1), 99)))


def tabla(npz, repite=4):
    plano, llano = modelo(), (0., 0.); casos = [("Plano, 60 mm/s", plano, 0, (.06, 0, 0), llano), ("Lateral, 30 mm/s", plano, 0, (0, .03, 0), llano), ("Giro, 0,25 rad/s", plano, 0, (0, 0, .25), llano),
             ("Subida de 8°", plano, 8, (.06, 0, 0), llano), ("Bajada de 8°", plano, -8, (.06, 0, 0), llano)]
    casos += [(f"Empuje adelante, {f} N", plano, 0, (.06, 0, 0), (f, 0.)) for f in (20, 25, 30, 35, 40)] + [(f"Empuje atrás, {f} N", plano, 0, (.06, 0, 0), (-f, 0.)) for f in (25, 30, 35, 40)]
    casos += [("Empuje lateral, 40 N", plano, 0, (.06, 0, 0), (0., 40.)), ("Bloques de hasta 20 mm", modelo(.02), 0, (.06, 0, 0), llano)]
    nombres = ["referencia"] + (["política"] if npz else []); print(f"{'prueba':26s}" + "".join(f"| {n}: caídas  inclinación  avance  fémur " for n in nombres))
    for nombre, m, cuesta, orden, emp in casos:
        a = np.radians(cuesta); m.opt.gravity[:] = [-9.81 * np.sin(a), 0, -9.81 * np.cos(a)]; fila = f"{nombre:26s}"
        for p in [None] + ([npz] if npz else []):
            R = [Robot(m, p, retardo=.01 + .01 * k, semilla=k).prueba(orden, empuje=emp) for k in range(repite)]
            fila += f"| {sum(r['cae'] for r in R)}/{repite}  {max(r['inc'] for r in R):5.1f}°  {np.mean([r['v'] for r in R]):5.0f} {'mm/s' if any(orden[:2]) else '°/s '}  {np.nanmax([r['fem'] for r in R] + [0]):.2f} N·m "
        print(fila, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("npz", nargs="?"); a.add_argument("--ver", action="store_true"); a.add_argument("--vx", type=float, default=.06); a.add_argument("--vy", type=float, default=0.); a.add_argument("--wz", type=float, default=0.); a = a.parse_args()
    if a.ver:
        import mujoco.viewer
        r = Robot(modelo(), a.npz)
        with mujoco.viewer.launch_passive(r.m, r.d) as v:
            while v.is_running(): t = time.time(); r.paso((a.vx, a.vy, a.wz)); v.sync(); time.sleep(max(0, C.DT - time.time() + t))
    else: tabla(a.npz)
