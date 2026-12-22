"""Comprobación rápida: compila el modelo, lo deja de pie 3 s y guarda una imagen."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy as np
from robot_learning.crab.model import build_xml, stand_ctrl
from robot_learning.crab.servo import Servos, place_standing

m = mujoco.MjModel.from_xml_string(build_xml())
d = mujoco.MjData(m)
print(f"masa total={m.body_mass.sum():.2f} kg  nq={m.nq} nu={m.nu}")
servos = Servos(m)
place_standing(m, d)
servos.step(d, stand_ctrl(), nstep=int(3 / m.opt.timestep))
z = d.qpos[2]
w, x, y, zq = d.qpos[3:7]
tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
print(f"altura torso={z:.3f} m  inclinación={tilt:.1f}°")
r = mujoco.Renderer(m, 480, 640)
cam = mujoco.MjvCamera(); cam.lookat[:] = [0.1, 0, 0.1]; cam.distance = 0.9; cam.azimuth = 135; cam.elevation = -25
r.update_scene(d, cam)
import matplotlib.pyplot as plt
out = os.path.expanduser("~/Projects/robot-learning/runs/crab_stand.png")
plt.imsave(out, r.render()); print("imagen:", out)
