import numpy as np
from scipy import special as sp
from scipy.integrate import quad

from pyhams import _core, depth, tables


def deep(H, V):
    return np.array(_core.deep_wave(H, V, *tables.wave_tables(), tables.bessel_table(60), [tables.NEAR, tables.FAR, tables.STEP, tables.STEP_D, tables.STEP_C]))


def test_against_the_integral():
    for H, V in [(0.3, -0.2), (0.0, -0.5), (1.0, -1.0), (5.0, -2.0), (12.0, -1.0), (3.0, -15.0), (25.0, -3.0)]:
        for kind, f in enumerate((lambda k: np.exp(k * V) * sp.j0(k * H), lambda k: -k * np.exp(k * V) * sp.j1(k * H))):
            total = quad(f, 0, 2, weight="cauchy", wvar=1.0, epsabs=1e-12, limit=400)[0]
            ends = np.linspace(2, 2 + 45 / abs(V), 40)
            total += sum(quad(lambda k: f(k) / (k - 1), a, b, epsabs=1e-13)[0] for a, b in zip(ends[:-1], ends[1:]))
            assert abs(tables.exact(H, V)[kind] - total) < 1e-10
            assert abs(deep(H, V)[kind].real - 2 * total) < 1e-6


def test_interpolation_and_derivatives():
    rng = np.random.default_rng(0)
    for largest in (2, 20, 50):
        for _ in range(300):
            d, c = 0.05 + largest * rng.random(), rng.random()
            H, V = d * np.sqrt(1 - c * c), -d * c
            w = deep(H, V)
            if d < 25:
                L, L_H = tables.exact(H, V)
                assert abs(w[0] - 2 * L - 2j * np.pi * np.exp(V) * sp.j0(H)) < 3e-6
                assert abs(w[1] - 2 * L_H + 2j * np.pi * np.exp(V) * sp.j1(H)) < 3e-6
            if H > 0.01 and V < -0.01:
                h = 1e-3
                dH = (deep(H + h, V) - deep(H - h, V)) / (2 * h)
                dV = (deep(H, V + h) - deep(H, V - h)) / (2 * h)
                np.testing.assert_allclose([dH[0], dV[0], dH[1], dV[1], dV[2]], w[1:], atol=1e-2 * max(1, d**-3))


def test_forms_for_finite_depth_agree():
    """The integral and the series are independent."""
    h, R, Z, up = 10.0, np.array([4.0, 5.0, 7.0, 9.0]), np.array([0.0, 3.0, 8.0]), np.array([1.0, 12.0, 17.0, 19.5])
    for K in (0.01, 0.1, 0.5, 1.1, 3.0, np.inf):
        a = depth._integral(R, Z, K, h, False)
        b = depth._series(R, Z, K, h) - depth._point(R, Z)
        np.testing.assert_allclose(a, b, atol=1e-11)
        near = depth._integral(R, up, K, h, True)[..., 0]
        far = (depth._series(R, up, K, h) - depth._point(R, up))[..., 0]
        for i, r in enumerate(R):
            for j, z in enumerate(up):
                image = 1 / np.hypot(r, 2 * h - z)
                far[i, j] -= -image if np.isinf(K) else image + K * deep(K * r, K * (z - 2 * h))[0]
        np.testing.assert_allclose(near, far, atol=1e-5)


def test_wave_number():
    for K, h in [(0.001, 10), (0.1, 10), (3, 10), (1, 500)]:
        k = depth.wave_number(K, h)
        assert abs(k * np.tanh(k * h) / K - 1) < 1e-12
