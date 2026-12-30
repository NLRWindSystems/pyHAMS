"""Tables of the free-surface part of the Green function in deep water.

With H = K R and V = K (z + zeta) <= 0, the potential of a unit source, for motion exp(-i w t), is

    G = 1/r + 1/r' + 2 K L(H, V) + 2 pi i K exp(V) J0(H),
    L = PV integral_0^inf exp(k V) J0(k H) / (k - 1) dk .

L satisfies dL/dV = L + 1/d, d = sqrt(H^2 + V^2). Integrating from V = 0, where L is known in terms of the Struve
and Bessel functions,

    L = exp(V) [ -pi/2 (H0(H) + Y0(H)) - integral_0^|V| exp(t) / sqrt(H^2 + t^2) dt ] .

L and dL/dH are tabulated here. All other first and second derivatives follow from them algebraically, because L is
harmonic. Close to the origin the logarithmic part -exp(V) J0(H) ln(d - V) is removed and the rest is tabulated in
polar coordinates. Far from the origin (d > FAR) an asymptotic series replaces the table.
"""
from functools import lru_cache

import numpy as np
from scipy import special as sp

NEAR, FAR = 2.0, 20.0  # limits, in d, of the polar and of the Cartesian table
STEP = 0.1  # spacing of the Cartesian table
STEP_D, STEP_C = 0.1, 0.05  # spacing of the polar table, in d and in |V| / d

_x, _w = np.polynomial.legendre.leggauss(200)


def _regular(H, V):
    """exp(-V) L + ln(d - V), and the integral of (exp(t) - 1) t-part of dL/dH; finite everywhere but at H = 0."""
    H, V = np.broadcast_arrays(np.asarray(H, float), np.asarray(V, float))
    depth = -V
    top = np.arcsinh(depth / np.where(H > 0, H, 1.0))
    s = 0.5 * top[..., None] * (_x + 1)
    t = H[..., None] * np.sinh(s)
    integral = np.sum(np.expm1(t) * _w, -1) * 0.5 * top
    axis = sp.expi(np.where(depth > 0, depth, 1.0)) - np.euler_gamma - np.log(np.where(depth > 0, depth, 1.0))
    integral = np.where(H > 0, integral, np.where(depth > 0, axis, 0.0))
    y = np.where(H > 0, 0.5 * np.pi * sp.y0(np.where(H > 0, H, 1.0)) - np.log(np.where(H > 0, H, 2.0) / 2), np.euler_gamma)
    return -0.5 * np.pi * sp.struve(0, H) - y - integral


def exact(H, V):
    """L and dL/dH by quadrature, for (H, V) other than (0, 0)."""
    H, V = np.broadcast_arrays(np.asarray(H, float), np.asarray(V, float))
    d = np.hypot(H, V)
    L = np.exp(V) * (_regular(H, V) - np.log((d - V) / 2))
    pos = H > 0
    h = np.where(pos, H, 1.0)
    top = np.arcsinh(-V / h)
    s = 0.5 * top[..., None] * (_x + 1)
    # exp(t) H / d^3 dt with t = H sinh(s)
    integral = np.sum(np.exp(h[..., None] * np.sinh(s)) / np.cosh(s) ** 2 * _w, -1) * 0.5 * top / h
    # d/dH (H0 + Y0) = 2/pi - H1 - Y1
    slope = np.exp(V) * (-1.0 + 0.5 * np.pi * (sp.struve(1, h) + sp.y1(h)) + integral)
    return L, np.where(pos, slope, 0.0)


def _end(f, first=False):
    """Replace the last (or first) row with the value extrapolated from its six neighbours."""
    weights = np.array([6.0, -15.0, 20.0, -15.0, 6.0, -1.0])
    if first:
        f[0] = np.tensordot(weights, f[1:7], 1)
    else:
        f[-1] = np.tensordot(weights, f[-2:-8:-1], 1)


@lru_cache(maxsize=1)
def wave_tables():
    """The two tables: polar[d, c] of (R, d R_H / H) and cartesian[H, |V|] of (L, dL/dH)."""
    d = STEP_D * np.arange(int(round(NEAR / STEP_D)) + 4)
    c = STEP_C * np.arange(int(round(1 / STEP_C)) + 1)
    D, C = np.meshgrid(d, c, indexing="ij")
    V, H = -D * C, D * np.sqrt(np.maximum(1 - C**2, 0.0))
    polar = np.zeros(D.shape + (2,))
    polar[0, :, 0] = -np.euler_gamma + np.log(2)
    a, b = (slice(1, None), slice(0, -1)), (slice(1, None), slice(None))
    J0, J1 = sp.j0(H), sp.j1(H)
    logarithm = np.log(np.where(D > 0, D - V, 1.0))
    L, L_H = exact(H[b], V[b])
    polar[b + (0,)] = L + (np.exp(V) * J0 * logarithm)[b]
    regular = L_H[:, :-1] - (np.exp(V) * J1 * logarithm)[a] + (np.exp(V) * J0)[a] * H[a] / (D * (D - V))[a]
    polar[a + (1,)] = regular * D[a] / H[a]
    _end(polar[1:, :, 1].T)  # on the axis H = 0
    _end(polar[..., 1], first=True)  # at the origin
    x = STEP * np.arange(int(round(FAR / STEP)) + 3)
    H, V = np.meshgrid(x, -x, indexing="ij")
    H[0, 0] = STEP  # the origin itself is not used
    return polar, np.stack(exact(H, V), -1)


def bessel_table(largest):
    """J0, J1, Y0, Y1 at multiples of STEP up to the given argument; the last two only from 0.5."""
    x = STEP * np.arange(int(largest / STEP) + 8)
    y = np.maximum(x, 0.5)
    return np.stack([sp.j0(x), sp.j1(x), sp.y0(y), sp.y1(y)], -1)
