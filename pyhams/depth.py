"""Green function for water of finite depth, as tables for one frequency.

With Z the vertical argument and R the horizontal distance, John's functions separate into

    G = E(R, z + zeta + 2 h) + E(R, z - zeta) ,
    E = 1/sqrt(R^2 + Z^2) + integral_0^inf (k + K) exp(-k h) cosh(k Z) J0(k R) / (k sinh(k h) - K cosh(k h)) dk ,

on a path below the poles.  E is also a series of the wave and of evanescent modes, which converges quickly when R is
not small compared with h.  The matrices of 1/r and of its images in the surface and in the seabed are computed exactly,
so what is left to tabulate is smooth:

    A = E(R, Z) - 1/sqrt(R^2 + Z^2)                                      for Z = z - zeta
    B = E(R, Z) - 1/sqrt(R^2 + Z^2) - 1/sqrt(R^2 + (2 h - Z)^2)          for Z = z + zeta + 2 h, far
    B = the same, without the wave part of deep water, K W(K R, K (Z - 2 h))      near

Every table has for its last axis f, f_R / R, f_Z, f_RZ / R, f_ZZ.
"""
from functools import lru_cache

import numpy as np
from scipy import special as sp

NODES = 300
GAUSS = np.polynomial.legendre.leggauss(NODES)


def wave_number(K, h):
    """Solution k of k tanh(k h) = K."""
    if K * h > 40 or np.isinf(K):
        return K
    k = max(K, np.sqrt(K / h))
    for _ in range(60):
        t = np.tanh(k * h)
        step = (k * t - K) / (t + k * h * (1 - t * t))
        k -= step
        if abs(step) < 1e-15 * k:
            break
    return k


def _stack(R, f, k, up, down, axis_J0, axis_J1):
    """Tables of sum over k of f J0(k R) (up + down), where up ~ exp(k Z) and down ~ exp(-k Z)."""
    even, odd = (up + down) * f[:, None], (up - down) * f[:, None]
    J, J1 = axis_J0, axis_J1  # J1 is (d/dR J0(k R)) / R
    return np.stack([J @ even, J1 @ even, J @ (k[:, None] * odd), J1 @ (k[:, None] * odd), J @ (k[:, None] ** 2 * even)], -1)


def _integral(R, Z, K, h, near):
    """The integral for A, or for B near when `near`."""
    x, w = GAUSS
    end = 45 / h
    k0 = wave_number(K, h)
    if np.isinf(K) or K > 1.5 * end:  # the poles cancel to rounding
        k, w = 0.5 * end * (x + 1), 0.5 * end * w
        k = k.astype(complex)
    else:
        a = 0.5 * (K + k0)
        half = min(a, max(8 / R.max(), 0.6 * (k0 - K)) if R.max() * a > 8 else a)
        half = max(half, 1.2 * (k0 - K) / 2)
        pieces = []
        if a - half > 1e-12:
            pieces.append((0.5 * (a - half) * (x + 1) + 0j, 0.5 * (a - half) * w))
        angle = 0.5 * np.pi * (x + 1)
        pieces.append((a - half * np.exp(1j * angle), -1j * half * np.exp(1j * angle) * 0.5 * np.pi * w))
        pieces.append((a + half + 0.5 * end * (x + 1) + 0j, 0.5 * end * w))
        k, w = (np.concatenate(p) for p in zip(*pieces))
    e = np.exp(-2 * k * h)
    if np.isinf(K):
        f, g = -1 / (1 + e), -1 / (1 + e)
        correction = np.exp(-4 * k * h)  # f + 1 = e / (1 + e)
        first = correction / (1 + e)
    else:
        D = (k - K) - (k + K) * e
        f = g = (k + K) / D
        first = (k + K) ** 2 * np.exp(-4 * k * h) / (D * (k - K))
    kZ = k[:, None] * Z
    down = np.exp(-kZ - 2 * k[:, None] * h) * (g * w)[:, None]
    up = np.exp(kZ) * (first * w)[:, None] if near else np.exp(kZ - 2 * k[:, None] * h) * (f * w)[:, None]
    kR = R[:, None] * k
    small = np.abs(kR) < 1e-3
    safe = np.where(small, 1.0, kR)
    J1 = np.where(small, 0.5 - kR**2 / 16, sp.jv(1, safe) / safe) * -(k**2)
    return _stack(R, np.ones(len(k)), k, up, down, sp.jv(0, kR), J1)


def _series(R, Z, K, h):
    """E for R > 0."""
    m = np.arange(1, 2 + int(36 * h / (np.pi * R.min())))
    if np.isinf(K):
        out, k = 0.0, (m - 0.5) * np.pi / h
        f = np.full(len(k), 2 / h)
    else:
        k0 = wave_number(K, h)
        e = np.exp(-2 * k0 * h)
        sech2 = 4 * e / (1 + e) ** 2
        front = 1j * np.pi * k0**2 * 2 / (1 + e) ** 2 / (k0**2 * h * sech2 + K)
        up, down = np.exp(k0 * (Z - 2 * h))[None], np.exp(-k0 * (Z + 2 * h))[None]
        H0 = sp.hankel1(0, k0 * R)[:, None]
        H1 = (-k0 * sp.hankel1(1, k0 * R) / R)[:, None]
        out = _stack(R, np.array([front]), np.array([k0]), up, down, H0, H1)
        # K = -k tan(k h), with k h in ((m - 1/2) pi, m pi)
        x = m * np.pi - np.arctan(K * h / (m * np.pi))
        for _ in range(50):
            g = x - m * np.pi + np.arctan(K * h / x)
            step = g / (1 - K * h / (x * x + (K * h) ** 2))
            x = x - step
            if np.max(np.abs(step)) < 1e-14 * x[0]:
                break
        k = x / h
        f = 2 * (k * k + K * K) / ((k * k + K * K) * h - K)
    kR = R[:, None] * k
    c, s = np.cos(k[:, None] * Z) * f[:, None], np.sin(k[:, None] * Z) * f[:, None]
    J, J1, kc = sp.k0(kR), -k * sp.k1(kR) / R[:, None], k[:, None]
    return out + np.stack([J @ c, J1 @ c, -J @ (kc * s), -J1 @ (kc * s), -J @ (kc**2 * c)], -1)


def _point(R, Z):
    """1/sqrt(R^2 + Z^2)."""
    R, Z = np.meshgrid(R, Z, indexing="ij")
    i = 1 / np.sqrt(R * R + Z * Z)
    i3 = i**3
    return np.stack([i, -i3, -Z * i3, 3 * Z * i3 * i * i, 3 * Z * Z * i3 * i * i - i3], -1)


def grid_tables(K, h, reach, draft, derivative=False):
    """See `Grid.pack`.  Bodies of almost the same size share their tables, so optimizations and derivatives rarely need new ones."""
    # sizes in steps of 2^(1/4)
    return _grid_tables(float(K), float(h), *(float(2 ** (np.ceil(4 * np.log2(max(x, 1e-6 * h)) + 1e-9) / 4)) for x in (reach, draft)), bool(derivative))


@lru_cache(maxsize=128)
def _grid_tables(K, h, reach, draft, derivative):
    arrays, numbers = Grid(K, h, reach, draft).pack(K, derivative)
    for x in arrays:
        x.flags.writeable = False
    return tuple(arrays), tuple(numbers)


class Grid:
    """Tables for one frequency: A for all R, B near for R < limit and B far beyond (None if not needed)."""

    def __init__(self, K, h, reach, draft):
        self.h, self.draft = h, min(draft, h)
        draft = self.draft
        smooth = K * h > 12  # what remains has no visible waves
        self.step = h / 20 if smooth else min(h / 20, 0.2 / wave_number(K, h))
        self.limit = reach + self.step if smooth or reach < 0.5 * h else 0.5 * h
        s = self.step
        self.Ra = s * np.arange(max(int(reach / s) + 5, 7))
        self.Za = s * np.arange(max(int(draft / s) + 5, 7))
        self.Rn = s * np.arange(int(self.limit / s) + 5)
        low = max(2 * h - 2 * draft, 0.0)
        self.Zb = low + s * np.arange(max(int((2 * h - low) / s) + 2, 7))
        # the stencil never needs values above the surface, which are smooth as well
        n = int(self.limit / s) - 2
        self.Rf = None if self.limit > reach else s * np.arange(n, max(int(reach / s) + 5, n + 7))

    def tables(self, K):
        h = self.h
        inner = self.Ra <= max(0.5 * h, self.Ra[6]) if self.limit < self.Ra[-1] else np.ones(len(self.Ra), bool)
        A = np.zeros((len(self.Ra), len(self.Za), 5), complex)
        A[inner] = _integral(self.Ra[inner], self.Za, K, h, False)
        if not inner.all():
            A[~inner] = _series(self.Ra[~inner], self.Za, K, h) - _point(self.Ra[~inner], self.Za)
        near = _integral(self.Rn, self.Zb, K, h, True)
        far = np.zeros((0, len(self.Zb), 5), complex)
        if self.Rf is not None:
            top = _point(self.Rf, 2 * h - self.Zb)
            top[..., 2:4] *= -1
            far = _series(self.Rf, self.Zb, K, h) - _point(self.Rf, self.Zb) - top
        return [A, near, far]

    def pack(self, K, derivative=False):
        """Arrays (R, Z, 5 or 8), the last three being d/dK of f, f_R / R and f_Z, and the numbers that describe them."""
        out = self.tables(K)
        if derivative:
            e = 1e-3 * K
            t = [self.tables(K + i * e) for i in (-2, -1, 1, 2)]
            out = [np.concatenate([a, ((8 * (c - b) - (d - z)) / (12 * e))[..., :3]], -1) for a, z, b, c, d in zip(out, *t)]
        far_start = self.Rf[0] if self.Rf is not None else 0.0
        return [np.ascontiguousarray(x) for x in out], [self.step, self.h, self.Zb[0], self.limit, far_start]
