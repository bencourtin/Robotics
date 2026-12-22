"""Pruebas de las medidas de estabilidad contra cálculos a mano.

Uso:
    uv run python -m robot_learning.crab.check_stability
"""
import numpy as np

from .stability import G_DOWN, nesm, predicted_margin, stability_margin, support_margin, zmp


def main():
    a, h = 0.25, 0.2
    sq = np.array([[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0.0]])
    com = np.array([0, 0, h])
    print("[1] Cuadrado de pies de lado 2a = 0.5 m en el suelo, CoM centrado a h = 0.2 m")
    print(f"    SSM 3D {support_margin(com, sq):.4f}  vs SSM 2D {stability_margin(com[:2], sq[:, :2]):.4f}  (esperado a = {a})")
    print(f"    NESM   {nesm(com, sq):.4f}  vs a mano sqrt(a²+h²) - h = {np.hypot(a, h) - h:.4f}")

    print("[2] Pies delanteros 10 cm más altos (escalón): el NESM ve las alturas, el SSM no")
    st = sq.copy()
    st[[0, 3], 2] = 0.10      # pies delanteros (x = +a) arriba
    c = np.array([0, 0, 0.25])
    # Arista lateral y = +a, de (a, a, 0.1) a (-a, a, 0): eje inclinado.
    A, B = st[0], st[1]
    u = (B - A) / np.linalg.norm(B - A)
    cen = A + ((c - A) @ u) * u
    R = np.linalg.norm(c - cen)
    hand = cen[2] + R * np.sqrt(1 - u[2] ** 2) - c[2]
    back = np.hypot(a, c[2]) - c[2]   # arista trasera (pies bajos): el CoM está más alto sobre ella
    print(f"    NESM {nesm(c, st):.4f} = arista trasera a mano {back:.4f} (la mínima) | arista lateral inclinada {hand:.4f}"
          f" | SSM {support_margin(c, st):.4f} (igual que en plano: no ve alturas)")

    print("[3] Pendiente: el mismo cuadrado inclinado 20° (gravedad girada) -> el margen cuesta abajo se reduce")
    th = np.radians(20)
    gdir = np.array([np.sin(th), 0, -np.cos(th)])  # cuesta abajo hacia +x
    tan_tip = a / h
    print(f"    SSM {support_margin(com, sq, gdir):.4f} (a mano: (a - h·tanθ)·cosθ = {(a - h*np.tan(th))*np.cos(th):.4f})"
          f" | NESM {nesm(com, sq, gdir):.4f} | vuelco a {np.degrees(np.arctan(tan_tip)):.0f}°")
    for deg in (30, 45, 51, 55):
        t = np.radians(deg)
        gd = np.array([np.sin(t), 0, -np.cos(t)])
        print(f"      a {deg}°: SSM {support_margin(com, sq, gd):+.4f}  NESM {nesm(com, sq, gd):+.4f}")

    print("[4] ZMP: CoM a 0.2 m acelerando 2 m/s² hacia +x")
    p = zmp(com, np.array([2.0, 0, 0]), 0.0)
    print(f"    ZMP x = {p[0]:+.4f} m (a mano -h·a/g = {-h*2/9.81:+.4f}) -> se mueve hacia atrás")

    print("[5] Margen predictivo: tres pies (trípode), CoM avanzando a 0.2 m/s durante 0.4 s de vuelo")
    tri = np.array([[0.3, 0.25, 0], [-0.3, 0.25, 0], [0.0, -0.3, 0]])
    c0 = np.array([0.0, 0.05, 0.2])
    print(f"    margen ahora {support_margin(c0, tri):.4f} m  |  al final del vuelo {predicted_margin(c0, [0.2, 0, 0], tri, 0.4):.4f} m")


if __name__ == "__main__":
    main()
