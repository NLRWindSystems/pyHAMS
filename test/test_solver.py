import numpy as np
import pytest
from meshes import cylinder, hemisphere

from pyhams import Solver

UNIT = dict(rho=1.0, g=1.0)


def test_hemisphere():
    """Hulme (1982), J. Fluid Mech. 121: added mass and damping over the displaced mass, at K a."""
    K = np.array([0.0, 0.1, 0.5, 1.0, np.inf])
    s = Solver(hemisphere(16, 16), True, True, **UNIT)
    r = s.solve(np.sqrt(K))
    m = 2 * np.pi / 3
    assert abs(s.volume / m - 1) < 5e-3
    np.testing.assert_allclose(r.added_mass[:, 2, 2] / m, [0.8310, 0.8627, 0.5861, 0.4284, 0.5], atol=3e-3)
    np.testing.assert_allclose(r.damping[1:4, 2, 2] / m / np.sqrt(K[1:4]), [0.1816, 0.3391, 0.2484], atol=2e-3)
    np.testing.assert_allclose(r.added_mass[[0, -1], 0, 0] / m, [0.5, 0.2732], atol=3e-3)
    np.testing.assert_allclose(r.added_mass, np.moveaxis(r.added_mass, 1, 2), atol=2e-3)


@pytest.mark.parametrize("depth", [np.inf, 1.7])
def test_symmetry_changes_nothing(depth):
    w, headings = np.array([0.3, 1.0, np.inf]), [0.0, 0.7]
    whole = hemisphere(5, 16, whole=True) * [1, 0.8, 1.2]
    a = Solver(whole, depth=depth, **UNIT).solve(w, headings)
    middle = whole.mean(1)
    for x, y in [(True, True), (True, False), (False, True)]:
        keep = (middle[:, 0] > 0) | (not x)
        keep &= (middle[:, 1] > 0) | (not y)
        b = Solver(whole[keep], x, y, depth=depth, **UNIT).solve(w, headings)
        for name in ("added_mass", "damping", "excitation"):
            np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-10)


@pytest.mark.parametrize("depth", [np.inf, 2.0])
def test_energy(depth):
    """The waves sent out carry the energy lost: B_ii = K / (8 pi rho g c) integral |X_i|^2 over the heading, c the group velocity."""
    w = np.array([0.6, 1.1])
    headings = 2 * np.pi * np.arange(24) / 24
    r = Solver(hemisphere(12, 12) * [1, 0.7, 1.2], True, True, depth=depth, **UNIT).solve(w, headings)
    from pyhams.depth import wave_number

    k = np.array([wave_number(x**2, depth) if np.isfinite(depth) else x**2 for x in w])
    group = 0.5 * w / k * (1 + (2 * k * depth / np.sinh(2 * k * depth) if np.isfinite(depth) else 0.0))
    far = np.mean(np.abs(r.excitation) ** 2, 1) * (k / (4 * group))[:, None]
    for i in (0, 1, 2):
        np.testing.assert_allclose(r.damping[:, i, i], far[:, i], rtol=5e-3)


def test_lid_removes_irregular_frequency():
    v, lid = cylinder(8)
    w = np.array([5.2, 5.333, 5.45])
    bare = Solver(v[~lid], True, True, rho=1.0, g=9.81).solve(w).added_mass[:, 2, 2]
    cured = Solver(v, True, True, lid, rho=1.0, g=9.81).solve(w).added_mass[:, 2, 2]
    bend = lambda a: abs(a[1] - 0.5 * (a[0] + a[2]))
    assert bend(cured) < 0.01 < bend(bare)
    low = np.array([1.0])
    a, b = Solver(v[~lid], True, True, rho=1.0, g=9.81).solve(low), Solver(v, True, True, lid, rho=1.0, g=9.81).solve(low)
    np.testing.assert_allclose(a.added_mass, b.added_mass, atol=1e-3)


@pytest.mark.parametrize("depth", [np.inf, 6.0])
@pytest.mark.parametrize("case", ["quarter", "whole", "lid"])
def test_derivatives(case, depth):
    rng = np.random.default_rng(1)
    lid = None
    if case == "quarter":
        v, x, y, center = hemisphere(4, 4) * [1, 0.8, 1.3], True, True, (0, 0, 0.2)
    elif case == "whole":
        v, x, y, center = hemisphere(3, 10, True) * [1, 0.8, 1.3] + [0.2, 0.1, 0], False, False, (0.1, 0, 0.2)
    else:
        (v, lid), x, y, center = cylinder(3), True, True, (0, 0, 0.2)
    w = np.array([0.4, 1.3, np.inf] + ([0.0] if np.isinf(depth) else []))
    make = lambda v: Solver(v, x, y, lid, center, depth, **UNIT)
    solver = make(v)
    r = solver.solve(w, [0.0, 0.6])
    waves = (np.isfinite(w) & (w > 0))[:, None, None]
    F = 2
    a = rng.normal(size=(F,) + r.added_mass.shape)
    b = rng.normal(size=a.shape) * waves
    e = (rng.normal(size=(F,) + r.excitation.shape) + 1j * rng.normal(size=(F,) + r.excitation.shape)) * waves
    J = lambda r: np.array([np.sum(a[i] * r.added_mass) + np.sum(b[i] * r.damping) + np.sum(e[i].conj() * r.excitation).real for i in range(F)])
    dv, dw = r.reverse(a, b, e)
    first = r.reverse(a[0], b[0], e[0])
    np.testing.assert_allclose(first[0], dv[0], atol=1e-12)
    d = v * 0.3 * np.sin(v @ rng.normal(size=(3, 3)))  # keeps the surface and the planes of symmetry
    # the steps are small, because the rule of integration changes with the distance between panels
    h = 1e-4
    g = [J(make(v + s * h * d).solve(w, [0.0, 0.6])) for s in (-2, -1, 1, 2)]
    fd = (8 * (g[2] - g[1]) - (g[3] - g[0])) / (12 * h)
    np.testing.assert_allclose(np.sum(dv * d, (1, 2, 3)), fd, rtol=1e-5, atol=1e-5)
    h = 2e-4
    for i in (0, 1):
        g = [J(solver.solve(w + s * h * (np.arange(len(w)) == i), [0.0, 0.6])) for s in (-2, -1, 1, 2)]
        np.testing.assert_allclose(dw[:, i], (8 * (g[2] - g[1]) - (g[3] - g[0])) / (12 * h), rtol=1e-5, atol=1e-5)


def test_wrong_input():
    v = hemisphere(3, 3, whole=True)
    with pytest.warns(UserWarning, match="counterclockwise"):
        Solver(v[:, ::-1])
    turned = v.copy()
    turned[3] = turned[3, ::-1]
    with pytest.warns(UserWarning, match="counterclockwise"):
        Solver(turned)
    with pytest.raises(ValueError, match="surface"):
        Solver(v + [0, 0, 1])
    with pytest.raises(ValueError, match="seabed"):
        Solver(v, depth=0.5)
    with pytest.raises(ValueError, match="symmetry"):
        Solver(v, True, True, center=(1, 0, 0))
    with pytest.raises(ValueError, match="no limit"):
        Solver(v, depth=5).solve(0.0)
