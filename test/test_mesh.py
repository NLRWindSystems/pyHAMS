import numpy as np
import pytest

from pyhams import Body, Member, Solver

MEMBERS = {
    "vertical": (dict(ends=[[1, 2, -20], [1, 2, 10]], size=[10.0, 10.0], panel=2.0), np.pi * 25 * 20),
    "downward": (dict(ends=[[1, 2, 10], [1, 2, -20]], size=[10.0, 10.0], panel=2.0), np.pi * 25 * 20),
    "steps": (dict(ends=[[0, 0, -100], [0, 0, 10]], size=[9.0, 9.0, 7.0, 7.0], stations=[0, 0.5, 0.6, 1], panel=3.0),
              np.pi / 4 * (81 * 55 + (81 + 63 + 49) / 3 * 11 + 49 * 34)),
    "plate": (dict(ends=[[0, 0, -20], [0, 0, 10]], size=[24.0, 24.0, 12.0, 12.0], stations=[0, 0.2, 0.2, 1], panel=3.0), np.pi / 4 * (24**2 * 6 + 144 * 14)),
    "inclined": (dict(ends=[[0, 0, -20], [15, 5, 10]], size=[6.0, 6.0], panel=1.5), np.pi * 9 * 20 * np.sqrt(15**2 + 5**2 + 30**2) / 30),
    "pontoon": (dict(ends=[[5, 0, -16.5], [45.5, 0, -16.5]], size=[[7.0, 12.5], [7.0, 12.5]], panel=2.5), 7 * 12.5 * 40.5),
    "tapered": (dict(ends=[[5, 3, -16.5], [35, 20, -10]], size=[[4.0, 6.0], [4.0, 3.0]], panel=2.0), 4 * 4.5 * np.sqrt(30**2 + 17**2 + 6.5**2)),
}


@pytest.mark.parametrize("name", MEMBERS)
def test_closed_and_right_volume(name):
    options, volume = MEMBERS[name]
    m = Member(**options, lid=True)
    s = Solver(m.vertices, lid=m.lid)  # warns if the mesh is not closed or faces inward
    assert abs(s.volume / volume - 1) < 1e-3
    through = max(e[2] for e in options["ends"]) > 0
    assert m.lid.any() == through
    side = np.linalg.norm(np.diff(m.vertices[:, [0, 1, 2, 3, 0]], axis=1), axis=2)
    assert side.max() < 1.3 * options["panel"]
    assert abs(m.vertices[..., 2].max()) < 1e-9 or not through


def test_first_side_is_vertical():
    m = Member([[5, 0, -16.5], [45.5, 0, -16.5]], [[7.0, 12.5], [7.0, 12.5]])
    assert np.ptp(m.vertices[..., 2]) == pytest.approx(7.0) and np.ptp(m.vertices[..., 1]) == pytest.approx(12.5)


@pytest.mark.parametrize("name", MEMBERS)
def test_derivatives_of_mesh(name):
    m = Member(**MEMBERS[name][0], lid=True)
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2,) + m.vertices.shape)
    ends, size = m.ends.copy(), m.size.copy()
    de, ds = rng.normal(size=ends.shape), rng.normal(size=size.shape)
    g = m.reverse(w)
    f = []
    for h in (-1e-5, 1e-5):
        m.set(ends + h * de, size + h * ds)
        f.append(np.sum(w * m.vertices, (1, 2, 3)))
    np.testing.assert_allclose(np.sum(g[0] * de, (1, 2)) + np.sum(g[1] * ds, tuple(range(1, 1 + ds.ndim))), (f[1] - f[0]) / 2e-5, rtol=1e-6)


def test_design_derivatives_of_hydrodynamics():
    """Added mass and excitation of a column and a pontoon by diameter, draft and spacing."""
    w = np.array([0.4, 0.9])

    def body(x):
        diameter, draft, spacing = x
        return [([[spacing, 0, -draft], [spacing, 0, 10]], [diameter, diameter]), ([[2, 0, -draft + 3], [spacing - 7, 0, -draft + 3]], [[4.0, 6.0]] * 2)]

    x = np.array([10.0, 20.0, 30.0])
    b = Body([Member(e, s, panel=4.0) for e, s in body(x)])
    r = Solver(b.vertices, depth=60.0).solve(w)
    wa, wx = np.zeros((2, 6, 6)), np.zeros((2, 1, 6), complex)
    wa[0, 0, 0], wx[1, 0, 2] = 1e-6, 1e-3 - 2e-3j
    J = lambda r: np.sum(wa * r.added_mass) + np.sum(wx.conj() * r.excitation).real
    parts = b.reverse(r.reverse(added_mass=wa, excitation=wx)[0])
    h = 1e-3
    for i in range(3):
        d = np.eye(3)[i]
        forward = 0.0
        for (ge, gs), (e1, s1), (e0, s0) in zip(parts, body(x + d), body(x)):  # the design is linear in x
            forward += np.sum(ge * (np.array(e1) - np.array(e0))) + np.sum(gs * (np.array(s1) - np.array(s0)))
        f = []
        for s in (-h, h):
            for m, (e, z) in zip(b.members, body(x + s * d)):
                m.set(e, z)
            f.append(J(Solver(b.vertices, depth=60.0).solve(w)))
        assert forward == pytest.approx((f[1] - f[0]) / (2 * h), rel=2e-3)


def test_refused_members():
    with pytest.raises(ValueError, match="above"):
        Member([[0, 0, 1], [0, 0, 5]], [2.0, 2.0])
    with pytest.raises(ValueError, match="cut"):
        Member([[0, 0, -0.5], [20, 0, 0.5]], [2.0, 2.0])
    m = Member([[0, 0, -10], [0, 0, 5]], [2.0, 2.0])
    with pytest.raises(ValueError, match="moved"):
        m.set(ends=[[0, 0, -10], [0, 0, -1]])


def semi(diameter=10.0, spacing=30.0, height=6.0):
    """A column, another one, and a pontoon whose ends lie inside of both and whose bottom is level with theirs."""
    return [([[0, 0, -20], [0, 0, 10]], [8.0, 8.0]), ([[spacing, 0, -20], [spacing, 0, 10]], [diameter, diameter]),
            ([[0, 0, -20 + height / 2], [spacing, 0, -20 + height / 2]], [[height, 5.0]] * 2)]


def test_union():
    """Volume of the union of columns and a pontoon, and nothing left inside."""
    b = Body([Member(e, s, panel=2.0, lid=True) for e, s in semi()], union=True)
    s = Solver(b.vertices, lid=b.lid)  # warns if the mesh is not closed
    c = lambda d, h: np.pi / 4 * d**2 * h
    # part of the pontoon in a column of radius r: half the disc, cut at a distance of 2.5 on both sides
    inside = lambda d: 2.5 * np.sqrt(d**2 / 4 - 6.25) + d**2 / 4 * np.arcsin(5 / d)
    exact = c(8, 20) + c(10, 20) + 6 * (5 * 30 - inside(8.0) - inside(10.0))
    assert s.volume == pytest.approx(exact, rel=2e-3)
    assert np.linalg.norm(s.N[~b.lid].sum(0)[:2]) < 1e-9 and abs(s.N[~b.lid].sum(0)[2] + c(8, 1) + c(10, 1)) < 1e-6
    c = b.vertices[~b.lid].mean(1)
    assert not np.any((np.hypot(c[:, 0], c[:, 1]) < 3.8) & (c[:, 2] > -19.9))
    # members that are apart stay as they are
    apart = [Member(e, s, panel=2.0) for e, s in semi()[:2]]
    np.testing.assert_array_equal(Body(apart, union=True).vertices.sum(), Body(apart).vertices.sum())
    # a member that is inside of another one leaves nothing
    small = Member([[0, 0, -10], [0, 0, -5]], [3.0, 3.0], panel=2.0)
    assert len(Body([apart[0], small], union=True).vertices) == len(apart[0].vertices)


def test_derivatives_of_union():
    b = Body([Member(e, s, panel=3.0, lid=True) for e, s in semi()], union=True)
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2,) + b.vertices.shape)
    g = b.reverse(w)
    start = [(m.ends.copy(), m.size.copy()) for m in b.members]
    change = [(rng.normal(size=e.shape), rng.normal(size=s.shape)) for e, s in start]
    f = []
    for h in (-1e-5, 1e-5):
        for m, (e, s), (de, ds) in zip(b.members, start, change):
            m.set(e + h * de, s + h * ds)
        f.append(np.sum(w * b.vertices, (1, 2, 3)))
    total = sum(np.sum(ge * de, (1, 2)) + np.sum(gs * ds, tuple(range(1, gs.ndim))) for (ge, gs), (de, ds) in zip(g, change))
    np.testing.assert_allclose(total, (f[1] - f[0]) / 2e-5, rtol=1e-6)
    # the mesh depends on the design only, not on what came before
    b.members[2].set(size=np.array([[6.0, 9.0]] * 2))
    assert Solver(b.vertices, lid=b.lid).volume > 0
    for m, (e, s) in zip(b.members, start):
        m.set(e, s)
    np.testing.assert_array_equal(b.vertices, Body(b.members, union=True).vertices)
