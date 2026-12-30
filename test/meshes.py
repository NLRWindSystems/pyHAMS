import numpy as np


def hemisphere(n_down, n_around, whole=False):
    """Panels of a hemisphere of radius 1, or a quarter of it."""
    t, p = np.linspace(0, np.pi / 2, n_down + 1), np.linspace(0, 2 * np.pi if whole else np.pi / 2, n_around + 1)
    x = lambda i, j: [np.sin(t[i]) * np.cos(p[j]), np.sin(t[i]) * np.sin(p[j]), -np.cos(t[i])]
    return np.array([[x(i, j), x(i, j + 1), x(i + 1, j + 1), x(i + 1, j)] for i in range(n_down) for j in range(n_around)])


def cylinder(n, draft=0.5):
    """A quarter of a cylinder of radius 1, and which panels belong to its lid."""
    t, r, z = np.linspace(0, np.pi / 2, n + 1), np.linspace(0, 1, n + 1), -draft * np.linspace(0, 1, n + 1)
    x = lambda a, j, z: [a * np.cos(t[j]), a * np.sin(t[j]), z]
    N = [(i, j) for i in range(n) for j in range(n)]
    wall = [[x(1, j, z[i + 1]), x(1, j + 1, z[i + 1]), x(1, j + 1, z[i]), x(1, j, z[i])] for i, j in N]
    disk = lambda z: [[x(r[i], j + 1, z), x(r[i + 1], j + 1, z), x(r[i + 1], j, z), x(r[i], j, z)] for i, j in N]
    return np.array(wall + disk(-draft) + disk(0.0)), np.arange(3 * n * n) >= 2 * n * n
