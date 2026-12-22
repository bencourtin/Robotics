"""Verifica el heightmap y los mapas del terreno.

  [1] Mapa vs. física: altura de TerrainMap frente a un rayo (mj_ray) sobre el hfield real.
  [2] Mapa percibido: los obstáculos ocultos NO están; los visibles sí.
  [3] Robot apoyado en varios puntos del terreno irregular: se sostiene y los pies quedan sobre
      la superficie del mapa.
  [4] Imágenes de todos los terrenos: runs/terrenos.png

Uso:
    uv run python -m robot_learning.crab.check_terrain
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from .gait import LEGS
from .model import FOOT_R, build_xml, stand_ctrl
from .servo import Servos, place_standing
from .terrain import TerrainSpec, generate

KINDS = ["rough", "slope", "slope_side", "steps", "obstacles", "mixed"]


def ray_z(m, d, x, y, geom_group=None):
    g = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 3.0]), np.array([0, 0, -1.0]), geom_group, 1, -1, g)
    return 3.0 - dist, int(g[0])


def test_map_vs_physics():
    print("[1] TerrainMap.h frente a mj_ray sobre el hfield")
    for k in KINDS:
        w = generate(TerrainSpec(kind=k, seed=1))
        m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=w.hfield))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        tm = w.true_map
        rng = np.random.default_rng(0)
        e_node, e_mid = [], []
        for _ in range(400):
            # En nodos de la rejilla (exacto) y en puntos intermedios (MuJoCo usa triángulos y el
            # mapa interpolación bilineal: ahí puede haber una diferencia pequeña).
            j, i = rng.integers(5, tm.H.shape[1] - 5), rng.integers(5, tm.H.shape[0] - 5)
            x, y = tm.x0 + j * tm.res, tm.y0 + i * tm.res
            z, g = ray_z(m, d, x, y)
            if g == tid:
                e_node.append(abs(z - tm.h(x, y)))
            xm, ym = x + rng.uniform(0, tm.res), y + rng.uniform(0, tm.res)
            z, g = ray_z(m, d, xm, ym)
            if g == tid:
                e_mid.append(abs(z - tm.h(xm, ym)))
        print(f"    {k:<11} nodos: error máx {1000*max(e_node):.2f} mm | entre nodos: p95 {1000*np.percentile(e_mid, 95):.2f} mm, máx {1000*max(e_mid):.2f} mm")


def test_perceived():
    print("[2] Mapa percibido vs. obstáculos (terreno 'obstacles')")
    w = generate(TerrainSpec(kind="obstacles", seed=1))
    vis, hid = [], []
    for o in w.obstacles:
        x, y, z = o.pos
        top = z + o.size[2]
        (hid if o.hidden else vis).append(top - w.perceived_map.h(x, y))
    print(f"    visibles ({len(vis)}): diferencia máx altura real - percibida {1000*max(np.abs(vis)):.1f} mm (debe ser ~0)")
    print(f"    ocultos  ({len(hid)}): el mapa percibido los 've' {1000*np.min(hid):.0f}–{1000*np.max(hid):.0f} mm más bajos (no están)")
    w2 = generate(TerrainSpec(kind="rough", seed=1, noise=0.005))
    diff = w2.perceived_map.H - w2.true_map.H
    print(f"    ruido del mapa (noise=5 mm): desviación medida {1000*diff.std():.1f} mm")


def test_standing():
    print("[3] Robot apoyado sobre el terreno irregular (amp 5 cm) en 6 puntos")
    w = generate(TerrainSpec(kind="rough", seed=2, amp=0.05))
    m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=w.hfield))
    d = mujoco.MjData(m)
    sv = Servos(m)
    tm = w.true_map
    for x, y in ((0.0, 0.0), (1.5, 0.0), (2.0, 0.3), (3.0, -0.4), (4.0, 0.2), (5.0, 0.0)):
        # Altura del suelo: la del pie más alto bajo la postura nominal (para no arrancar enterrado).
        place_standing(m, d, xy=(x, y))
        mujoco.mj_forward(m, d)
        feet = np.array([d.geom(f"{n}_foot").xpos[:2] for n in LEGS])
        ground = max(tm.h(fx, fy) for fx, fy in feet)
        place_standing(m, d, xy=(x, y), ground=ground, z_extra=0.01)
        sv.step(d, stand_ctrl(), 1000)
        feet3 = np.array([d.geom(f"{n}_foot").xpos for n in LEGS])
        gap = feet3[:, 2] - FOOT_R - tm.h(feet3[:, 0], feet3[:, 1])
        touch = np.array([d.sensor(f"{n}_touch").data[0] for n in LEGS])
        R = d.xmat[1].reshape(3, 3)
        tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
        print(f"    ({x:.1f}, {y:+.1f}): pies apoyados {int((touch > 1).sum())}/6 | altura pie - suelo del mapa:"
              f" [{1000*gap.min():+.0f}, {1000*gap.max():+.0f}] mm | inclinación torso {tilt:.1f}°")


def render_all():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, k in zip(axs.flat, KINDS):
        w = generate(TerrainSpec(kind=k, seed=1))
        m = mujoco.MjModel.from_xml_string(build_xml(False, hfield=w.hfield))
        d = mujoco.MjData(m)
        place_standing(m, d)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 360, 560)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [2.4 if k != "mixed" else 4.0, 0, 0.1]
        cam.distance, cam.azimuth, cam.elevation = (4.0 if k != "mixed" else 6.5), 215, -28
        r.update_scene(d, cam)
        ax.imshow(r.render())
        ax.set_title(k)
        ax.axis("off")
        r.close()
    fig.tight_layout()
    fig.savefig("runs/terrenos.png", dpi=100)
    print("[4] imágenes: runs/terrenos.png")


def main():
    test_map_vs_physics()
    test_perceived()
    test_standing()
    render_all()


if __name__ == "__main__":
    main()
