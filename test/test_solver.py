import json
import os

import numpy as np
import pytest
from meshes import cylinder, hemisphere

from pyhams import Body, Member, Solver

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


@pytest.mark.parametrize("depth", [np.inf, 2.0])
def test_waves_far_away(depth):
    """The waves that leave the body carry the energy that the incident wave loses, and that of the damping."""
    w, headings, n = np.array([0.6, 1.1]), np.array([0.0, 0.7]), 48
    far = 2 * np.pi * np.arange(n) / n
    s = Solver(hemisphere(12, 12) * [1.5, 0.8, 1.2], True, True, depth=depth, **UNIT).solve(w, headings, np.append(far, headings))
    ahead = s.scattering[:, [0, 1], [n, n + 1]]
    np.testing.assert_allclose(-ahead.real, np.mean(abs(s.scattering[..., :n]) ** 2, -1), rtol=0.01)
    k, flux = np.array([s.solver._momentum(x) for x in w]).T
    power = (8 * flux * w / k**2)[:, None, None] * np.einsum("wti,wtj->wij", s.radiation[:, :n].conj(), s.radiation[:, :n]) / n
    loss = w[:, None, None] ** 2 * s.damping
    size = np.sqrt(np.einsum("wii->wi", loss))
    assert np.all(abs(power - loss) < 0.01 * size[:, :, None] * size[:, None, :] + 1e-9)


@pytest.mark.parametrize("depth", [np.inf, 2.0])
def test_drift(depth):
    w, headings, n = np.array([0.5, 1.0, 1.4]), np.array([0.0, 0.7]), 32
    far = 2 * np.pi * np.arange(n) / n
    make = lambda v, *sym: Solver(v, *sym, depth=depth, **UNIT).solve(w, headings, far)
    a, b = make(hemisphere(5, 16, True)), make(hemisphere(5, 4), True, True)
    np.testing.assert_allclose(a.scattering, b.scattering, atol=1e-9)
    np.testing.assert_allclose(a.radiation, b.radiation, atol=1e-9)
    d = a.drift()
    assert np.all(np.diff(d[:, 0, 0]) > 0) and d[0, 0, 0] > 0
    np.testing.assert_allclose(d[:, 0, 1], 0, atol=1e-9)
    np.testing.assert_allclose(d[:, 1], np.linalg.norm(d[:, 1], axis=1)[:, None] * [np.cos(0.7), np.sin(0.7)], rtol=0.01)  # round body
    with pytest.raises(ValueError, match="evenly"):
        Solver(hemisphere(3, 3), True, True, **UNIT).solve(1.0, 0.0, [0.0, 1.0, 2.0]).drift()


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
    far = [0.3, 2.0, 4.5]
    make = lambda v: Solver(v, x, y, lid, center, depth, **UNIT)
    solver = make(v)
    r = solver.solve(w, [0.0, 0.6], far)
    waves = (np.isfinite(w) & (w > 0))[:, None, None]
    F = 2
    c = lambda shape: (rng.normal(size=(F,) + shape) + 1j * rng.normal(size=(F,) + shape)) * waves
    a = rng.normal(size=(F,) + r.added_mass.shape)
    b = rng.normal(size=a.shape) * waves
    e, s, q = c(r.excitation.shape), c(r.scattering.shape), c(r.radiation.shape)
    J = lambda r: np.array([np.sum(a[i] * r.added_mass) + np.sum(b[i] * r.damping) 
                            + sum(np.sum(u[i].conj() * v).real for u, v in ((e, r.excitation), (s, r.scattering), (q, r.radiation))) for i in range(F)])
    dv, dw = r.reverse(a, b, e, s, q)
    first = r.reverse(a[0], b[0], e[0], s[0], q[0])
    np.testing.assert_allclose(first[0], dv[0], atol=1e-12)
    d = v * 0.3 * np.sin(v @ rng.normal(size=(3, 3)))  # keeps the surface and the planes of symmetry
    # the steps are small, because the rule of integration changes with the distance between panels
    h = 1e-4
    g = [J(make(v + z * h * d).solve(w, [0.0, 0.6], far)) for z in (-2, -1, 1, 2)]
    fd = (8 * (g[2] - g[1]) - (g[3] - g[0])) / (12 * h)
    np.testing.assert_allclose(np.sum(dv * d, (1, 2, 3)), fd, rtol=1e-5, atol=1e-5)
    h = 2e-4
    for i in (0, 1):
        g = [J(solver.solve(w + z * h * (np.arange(len(w)) == i), [0.0, 0.6], far)) for z in (-2, -1, 1, 2)]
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


@pytest.mark.parametrize("depth", ["deep", "30"])
def test_against_capytaine(depth):
    """Signs, phases and the center of rotation, on the same panels: no symmetry, center away from the origin, waves in odd directions.

    The conventions of both are the same: motion exp(-i w t), normal into the water, wave potential -i g / w exp(k z + i k x)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capytaine.json")) as f:
        data = json.load(f)
    b = Body([Member([[-9, 4, -12], [-9, 4, 5]], [7.0, 7.0], panel=2.5), Member([[11, -3, -8], [11, -3, 5]], [4.0, 4.0], panel=2.5),
              Member([[-4, 2, -9], [8, -2, -6]], [[2.0, 3.0]] * 2, panel=2.5)])
    r = Solver(b.vertices, center=(3, -2, -5), depth=np.inf if depth == "deep" else 30.0, rho=1025.0, g=9.81).solve(data["omega"], data["headings"])
    d = data[depth]
    for name in ("added_mass", "damping"):
        x = np.reshape(d[name], (-1, 6, 6))
        size = np.sqrt(np.einsum("wii->wi", x))
        assert np.all(abs(getattr(r, name) - x) < 5e-3 * size[:, :, None] * size[:, None, :])
    x = (np.array(d["real"]) + 1j * np.array(d["imag"])).reshape(r.excitation.shape)
    assert np.all(abs(r.excitation - x) < 1e-2 * abs(x).max(1, keepdims=True))


def test_against_wamit():
    """VolturnUS-S: the WAMIT results of the reference turbine IEA-15-240-RWT, for periods of 12.57 and 7.39 s and waves at 30 deg."""
    added = np.array([[13364.2, 13364.2, 28933.9, 12936800, 12936110, 27512880], [13625.6, 13625.7, 22789.1, 10711700, 10711130, 27874660]])
    damping = np.array([[1486.42, 1486.40, 2430.51, 255302, 255310, 88573.2], [4221.96, 4221.96, 2272.28, 1830032, 1829906, 12041310]])
    force = np.array([[41.1641 + 411.602j, -30.6886 + 246.571j, -435.938 + 43.4185j, -1591.73 + 3111.14j, -1236.02 - 5165.94j, 6.37844 + 3734.84j],
                      [2.81925 + 48.8104j, -105.714 + 62.0745j, -229.032 + 18.7113j, 6721.75 + 3414.06j, -1109.33 - 7993.23j, 6006.48 + 24668.4j]])
    radius, members = 51.75, [Member([[0, 0, -20], [0, 0, 15]], [10.0, 10.0], panel=3.0)]
    for a in np.radians([180, 60, -60]):
        x, y = radius * np.cos(a), radius * np.sin(a)
        members += [Member([[x, y, -20], [x, y, 15]], [12.5, 12.5], panel=3.0), Member([[0, 0, -16.5], [x, y, -16.5]], [[7.0, 12.5]] * 2, panel=3.0)]
    s = Solver(Body(members, union=True).vertices, depth=200.0, rho=1025.0, g=9.81)
    assert s.volume == pytest.approx(20206.3, rel=2e-3)
    w = 2 * np.pi / np.array([12.56637, 7.391982])
    r = s.solve(w, [np.pi / 6])
    np.testing.assert_allclose(np.einsum("wii->wi", r.added_mass) / 1025, added, rtol=0.045)
    np.testing.assert_allclose(np.einsum("wii->wi", r.damping) / 1025 / w[:, None], damping, rtol=0.16)
    x = r.excitation[:, 0].conj() / 1025 / 9.81  # WAMIT is for motion exp(+i w t)
    assert np.all(abs(x - force) < 0.05 * abs(force).clip([[400, 400, 400, 8000, 8000, 20000]]))
