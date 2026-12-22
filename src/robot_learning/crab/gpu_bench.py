"""¿Sirve MuJoCo Warp (GPU) para el cangrejo? Compara física y velocidad con MuJoCo en CPU.

  [1] Física: se graba en CPU una caminata (objetivos, velocidades y feedforward del controlador)
      y se REPRODUCE en lazo abierto en CPU y en GPU. Si la física es la misma, el robot debe
      recorrer casi lo mismo. (No serán idénticas: la GPU usa float32 y el contacto es caótico.)
  [2] Velocidad: pasos de CONTROL por segundo (cada uno = 10 pasos de física, 50 Hz) según el
      número de mundos en paralelo.

El servo (PD + curva torque-velocidad de servo.py) corre como kernel de Warp a 500 Hz.

Usa un entorno aparte (la versión de Warp debe coincidir con la de MuJoCo, 3.13):
    PYTHONPATH=src .venv-gpu/bin/python -m robot_learning.crab.gpu_bench
"""
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .classic import CTRL_DT, ClassicWalker
from .model import build_xml, stand_ctrl
from .servo import Servos, place_standing
from .terrain import TerrainSpec, generate
from .terrain_walker import TerrainWalker


@wp.kernel
def servo_kernel(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                 tlen: wp.array2d(dtype=float), tvel: wp.array2d(dtype=float),
                 qadr: wp.array(dtype=int), vadr: wp.array(dtype=int), tid: wp.array(dtype=int),
                 kp: wp.array(dtype=float), kd: wp.array(dtype=float),
                 stall: wp.array(dtype=float), w0: wp.array(dtype=float),
                 q_t: wp.array2d(dtype=float), qd_t: wp.array2d(dtype=float), ff: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float)):
    """Misma ley que servo.Servos.torque, un hilo por (mundo, actuador)."""
    w, i = wp.tid()
    # Variables explícitas (float(0.0) = variable mutable en Warp), una asignación por línea.
    q = float(0.0)
    qd = float(0.0)
    t = tid[i]
    if t >= 0:                           # pinza: actuador sobre tendón
        q = tlen[w, t]
        qd = tvel[w, t]
    else:
        q = qpos[w, qadr[i]]
        qd = qvel[w, vadr[i]]
    tau = kp[i] * (q_t[w, i] - q) + kd[i] * (qd_t[w, i] - qd) + ff[w, i]
    hi = stall[i] * (1.0 - qd / w0[i])
    lo = -stall[i] * (1.0 + qd / w0[i])
    ctrl[w, i] = wp.clamp(tau, wp.min(lo, hi), wp.max(lo, hi))


class GpuSim:
    """N copias del robot en la GPU, con el servo dentro del bucle de física."""

    def __init__(self, m, d, nworld, nconmax=48, njmax=300):
        self.m, self.n = m, nworld
        self.mm = mjw.put_model(m)
        self.dd = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax, njmax=njmax)
        sv = Servos(m)
        nu = m.nu
        qadr, vadr, tid = np.zeros(nu, int), np.zeros(nu, int), np.full(nu, -1)
        qadr[sv.j_idx], vadr[sv.j_idx], tid[sv.t_idx] = sv.qadr, sv.vadr, sv.tid
        ia = lambda a: wp.array(a.astype(np.int32), dtype=int)
        fa = lambda a: wp.array(np.asarray(a, np.float32), dtype=float)
        self.par = [ia(qadr), ia(vadr), ia(tid), fa(sv.kp), fa(sv.kd), fa(sv.tau_stall), fa(sv.omega0)]
        self.q_t, self.qd_t, self.ff = (wp.zeros((nworld, nu), dtype=float) for _ in range(3))
        self.graph = None
        if wp.get_device().is_cuda:           # grabar el grafo: evita relanzar kernels desde Python
            with wp.ScopedCapture() as cap:
                self._once()
            self.graph = cap.graph

    def _once(self):
        wp.launch(servo_kernel, dim=(self.n, self.m.nu),
                  inputs=[self.dd.qpos, self.dd.qvel, self.dd.ten_length, self.dd.ten_velocity,
                          *self.par, self.q_t, self.qd_t, self.ff], outputs=[self.dd.ctrl])
        mjw.step(self.mm, self.dd)

    def set_targets(self, q, qd, ff):
        for a, v in ((self.q_t, q), (self.qd_t, qd), (self.ff, ff)):
            a.assign(np.broadcast_to(np.asarray(v, np.float32), (self.n, self.m.nu)))

    def step(self, nsub):
        for _ in range(nsub):
            wp.capture_launch(self.graph) if self.graph else self._once()


def record(m, d, w, cmd, secs):
    """Camina en CPU en lazo cerrado y devuelve el estado inicial y la secuencia de mandos."""
    place_standing(m, d)
    w.servos.step(d, stand_ctrl(), 250)
    w.reset(d)
    s0 = (d.qpos.copy(), d.qvel.copy())
    seq = []
    for _ in range(int(secs / CTRL_DT)):
        q = w.control(d, cmd)
        seq.append((q.copy(), np.array(w.qd_target), np.array(w.tau_ff)))
        w.servos.step(d, q, 5, tau_ff=w.tau_ff, qd_target=w.qd_target)
    return s0, seq, d.qpos[:3].copy()


CASES = {"plano": ("plano, clásico", None, 5.0), "irregular": ("irregular, variante D", "rough", 10.0)}


def test_physics(cases=tuple(CASES)):
    print("[1] Física: misma secuencia de mandos en lazo abierto, CPU vs GPU (16 mundos)")
    for name, kind, secs in (CASES[c] for c in cases):
        world = generate(TerrainSpec(kind=kind, amp=0.05)) if kind else None
        m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=world.hfield if world else None))
        d = mujoco.MjData(m)
        w = TerrainWalker(m, world.perceived_map, footholds="planned", slope=True) if kind else ClassicWalker(m, "tripod")
        (q0, v0), seq, _ = record(m, d, w, (0.1, 0, 0), secs)
        sv = Servos(m)

        def cpu(noise):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = q0, v0
            d.qpos[7:25] += noise
            mujoco.mj_forward(m, d)
            for q, qd, ff in seq:
                sv.step(d, q, 5, tau_ff=ff, qd_target=qd)
            return d.qpos[:3].copy()

        ref = cpu(0.0)
        # Cuánto cambia la propia CPU con una perturbación mínima: es la vara de medir del caos.
        rng = np.random.default_rng(0)
        spread = np.array([cpu(rng.normal(0, 1e-5, 18)) for _ in range(4)])
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q0, v0
        mujoco.mj_forward(m, d)
        g = GpuSim(m, d, 16)
        for q, qd, ff in seq:
            g.set_targets(q, qd, ff)
            g.step(5)
        p = g.dd.qpos.numpy()[:, :3]
        print(f"    {name:<22} CPU x={ref[0]:.3f} y={ref[1]:+.3f} z={ref[2]:.3f} (dispersión de la CPU ±{1000*np.abs(spread-ref).max():.1f} mm)")
        print(f"    {'':<22} GPU x={p[:,0].mean():.3f} y={p[:,1].mean():+.3f} z={p[:,2].mean():.3f}"
              f"  -> diferencia máx {1000*np.abs(p-ref).max():.1f} mm")


def test_speed():
    print("[2] Velocidad (pasos de control a 50 Hz por segundo; terreno mixto con heightmap)")
    world = generate(TerrainSpec(kind="mixed"))
    m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=world.hfield))
    d = mujoco.MjData(m)
    place_standing(m, d)
    mujoco.mj_forward(m, d)
    base = stand_ctrl()
    rng = np.random.default_rng(0)
    for n in (256, 1024, 2048, 4096, 8192):
        try:
            g = GpuSim(m, d, n)
            tgt = np.tile(base, (n, 1))
            def cycle(k):
                tgt[:, :18] = base[:18] + 0.15 * np.sin(0.3 * k + np.arange(18)) + rng.normal(0, 0.03, (n, 18))
                g.set_targets(tgt, 0.0 * tgt, 0.0 * tgt)
                g.step(10)
            for k in range(5):
                cycle(k)
            wp.synchronize()
            t = time.time()
            for k in range(50):
                cycle(5 + k)
            wp.synchronize()
            dt = time.time() - t
            bad = int((~np.isfinite(g.dd.qpos.numpy()).all(1)).sum())
            mem = wp.get_device("cuda:0")
            print(f"    {n:>5} mundos: {n*50/dt:>10,.0f} pasos/s | memoria GPU usada {(mem.total_memory-mem.free_memory)/2**30:.1f} GB | mundos con NaN {bad}"
                  f" | contactos activos/mundo {int(g.dd.nacon.numpy()[0])/n:.1f}")
            del g
        except Exception as e:
            print(f"    {n:>5} mundos: falla ({type(e).__name__}: {str(e)[:120]})")
            break


if __name__ == "__main__":
    import sys
    wp.config.quiet = True
    what = sys.argv[1:] or [*CASES, "velocidad"]     # p.ej.: gpu_bench plano | irregular | velocidad
    for c in what:
        test_speed() if c == "velocidad" else test_physics((c,))
