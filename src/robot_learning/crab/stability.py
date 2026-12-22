"""Estabilidad estática: polígono de apoyo y margen de estabilidad.

Un robot con patas está estáticamente estable si la proyección vertical de su centro de
masas (CoM) cae DENTRO del polígono convexo que forman los pies apoyados.
El margen de estabilidad estática (SSM) es la distancia del CoM al borde más cercano:
  SSM > 0  -> estable (cuánto "aguanta" antes de volcar)
  SSM < 0  -> el CoM está fuera: si se queda quieto, vuelca (solo la dinámica lo salva)
Con menos de 3 pies no hay polígono (una línea o un punto): SSM = -inf.
"""
from __future__ import annotations

import numpy as np


def _cross2(a, b) -> float:
    return a[0] * b[1] - a[1] * b[0]


def convex_hull(points) -> np.ndarray:
    """Envolvente convexa 2D (algoritmo de la cadena monótona), en sentido antihorario."""
    P = sorted(map(tuple, np.asarray(points)[:, :2]))
    if len(P) < 3:
        return np.array(P)

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and _cross2(np.subtract(h[-1], h[-2]), np.subtract(p, h[-2])) <= 0:
                h.pop()
            h.append(p)
        return h

    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def stability_margin(com_xy, feet_xy) -> float:
    """Distancia con signo del CoM al borde del polígono de apoyo (positiva = dentro)."""
    H = convex_hull(feet_xy)
    if len(H) < 3:
        return -np.inf
    c = np.asarray(com_xy)[:2]
    d = np.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        # En un polígono antihorario, el interior queda a la IZQUIERDA de cada arista.
        d = min(d, _cross2(e, c - a) / np.linalg.norm(e))
    return d


def ray_to_hull(c, u, H) -> float:
    """Distancia desde c en dirección u hasta el borde del polígono convexo H."""
    best = np.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        M = np.array([u, -e]).T
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        t, s = np.linalg.solve(M, a - c)
        if t > 0 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return best


# =====================================================================================
# Estabilidad en TERRENO IRREGULAR (pies a distintas alturas, pendientes)
# =====================================================================================
G_DOWN = np.array([0.0, 0.0, -1.0])


def hull_indices(P2) -> list[int]:
    """Índices de la envolvente convexa 2D en sentido antihorario."""
    P2 = np.asarray(P2)
    order = sorted(range(len(P2)), key=lambda i: (P2[i, 0], P2[i, 1]))
    if len(order) < 3:
        return order

    def half(idx):
        h = []
        for i in idx:
            while len(h) >= 2 and _cross2(P2[h[-1]] - P2[h[-2]], P2[i] - P2[h[-2]]) <= 0:
                h.pop()
            h.append(i)
        return h

    lo, up = half(order), half(order[::-1])
    return lo[:-1] + up[:-1]


def plane_basis(gdir=G_DOWN):
    """Dos vectores unitarios perpendiculares a la gravedad (el "suelo ideal")."""
    g = np.asarray(gdir, float) / np.linalg.norm(gdir)
    a = np.array([1.0, 0, 0]) if abs(g[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = a - (a @ g) * g
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(g, e1)


def project(points, gdir=G_DOWN):
    """Proyecta puntos 3D sobre el plano perpendicular a la gravedad (coordenadas 2D)."""
    e1, e2 = plane_basis(gdir)
    P = np.atleast_2d(points)
    return np.stack([P @ e1, P @ e2], 1)


def support_margin(com, feet, gdir=G_DOWN) -> float:
    """SSM generalizado: distancia (con signo) del CoM al borde del polígono de apoyo,
    medida en el plano perpendicular a la gravedad. Con g = -z coincide con stability_margin."""
    feet = np.asarray(feet)
    if len(feet) < 3:
        return -np.inf
    return stability_margin(project(com, gdir)[0], project(feet, gdir))


def nesm(com, feet, gdir=G_DOWN) -> float:
    """Margen de estabilidad ENERGÉTICO normalizado (Hirose): la mínima altura que hay que
    SUBIR el CoM para que el robot vuelque sobre alguna arista del polígono de apoyo (en m;
    multiplicado por m·g es una energía).

    Para cada arista (pies a, b): al volcar alrededor del eje a-b, el CoM describe un círculo
    de radio R alrededor del eje. Vuelca cuando pasa por el punto MÁS ALTO de ese círculo:
        z_top = z_centro + R·sqrt(1 - u_z²)      (u = dirección del eje)
        NESM_arista = z_top - z_CoM
    A diferencia del SSM, "sabe" que una arista con un pie alto y otro bajo (escalón,
    pendiente) es más fácil de volcar: el eje está inclinado y el CoM sube menos.
    Si el CoM está fuera del polígono, devuelve un valor negativo (ya está volcando).
    """
    feet = np.asarray(feet, float)
    if len(feet) < 3:
        return -np.inf
    g = np.asarray(gdir, float) / np.linalg.norm(gdir)
    up = -g
    P2 = project(feet, g)
    c2 = project(com, g)[0]
    idx = hull_indices(P2)
    best = np.inf
    for k in range(len(idx)):
        ia, ib = idx[k], idx[(k + 1) % len(idx)]
        a, b = feet[ia], feet[ib]
        u = (b - a) / np.linalg.norm(b - a)
        center = a + ((com - a) @ u) * u
        R = np.linalg.norm(com - center)
        uz = u @ up
        z_top = center @ up + R * np.sqrt(max(1 - uz * uz, 0.0))
        h = z_top - com @ up
        inside = _cross2(P2[ib] - P2[ia], c2 - P2[ia]) >= 0
        best = min(best, h if inside else -h)
    return best


def zmp(com, acc, ground_h, g=9.81, gdir=G_DOWN):
    """ZMP aproximado (modelo carro-mesa): punto del suelo donde el momento de las fuerzas
    de contacto es nulo. Con el CoM a altura h sobre el suelo y aceleración horizontal a:
        p_zmp = p_com - (h / g) · a
    Si el robot acelera hacia delante, el ZMP se va hacia ATRÁS: un margen estático que
    parecía bueno puede no serlo mientras el cuerpo acelera."""
    com = np.asarray(com, float)
    h = com[2] - ground_h
    p = com.copy()
    p[:2] = com[:2] - h / g * np.asarray(acc, float)[:2]
    p[2] = ground_h
    return p


def predicted_margin(com, com_vel, feet, t_ahead, gdir=G_DOWN) -> float:
    """Margen estático con el CoM donde ESTARÁ dentro de t_ahead (p.ej. al final del vuelo
    de la pata que se quiere levantar), suponiendo velocidad constante."""
    return support_margin(np.asarray(com) + np.asarray(com_vel) * t_ahead, feet, gdir)
