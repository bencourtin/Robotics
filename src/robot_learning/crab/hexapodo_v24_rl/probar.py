"""Comprueba el paquete antes de entrenar: el entorno corre, la acción cero camina y la observación de JAX es igual a la de NumPy."""
import time
import jax, jax.numpy as jp, numpy as np
import config as C, control as K
from env import Hexapodo

print("dispositivo:", jax.devices()[0])
r = np.random.default_rng(0); e = 0.
for _ in range(50):
    o = r.uniform(-1, 1, 3) * [C.VX, C.VY, C.WZ]; f, a = r.uniform(), r.uniform()
    e = max(e, np.abs(K.referencia(np, f, a, o) - np.array(K.referencia(jp, f, a, o))).max())
print(f"marcha JAX = NumPy: {'bien' if e < 1e-4 else 'FALLA'} (diferencia {e:.1e} rad)")

env = Hexapodo(azar=False, empujes=False); paso = jax.jit(env.step); s = jax.jit(env.reset)(jax.random.PRNGKey(0)); orden = jp.array([.06, 0., 0.])
s.info["orden"], s.info["n"] = orden, jp.array(0); pol = K.PoliticaNumpy(); t = time.time(); x0 = None; dif = 0.
for i in range(240):
    s = paso(s, jp.zeros(18)); d = s.pipeline_state
    if i == 0: print(f"compiló en {time.time()-t:.0f} s")
    if i == 100: x0 = np.array(d.qpos)
    pol.paso(np.zeros(3), np.zeros(3), orden, np.zeros(18), np.zeros(18)); dif = max(dif, abs(pol.fase - float(s.info["fase"])))
x = np.array(d.qpos); v = np.linalg.norm(x[:2] - x0[:2]) / (139 * C.DT) * 1000
print(f"acción cero avanza a {v:.0f} mm/s con orden de 60: {'bien' if 50 < v < 65 and not s.done else 'FALLA'}")
print(f"fase JAX = NumPy: {'bien' if dif < 1e-3 else 'FALLA'}")
