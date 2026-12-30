"""Panel meshes of straight members with circular or rectangular cross-section, with derivatives.

The number of panels is fixed when a member is made. After that the corners are smooth functions of its ends and sizes, also where the
member goes through the water surface, so that the mesh follows a design without jumps.
"""
import numpy as np


class Member:
    """Wetted surface of a straight member, closed at its ends.

    Parameters
    ----------
    ends : array_like (2, 3)
        end points (m) of the axis
    size : array_like (n,) or (n, 2)
        diameters, or lengths of the two sides, at the stations
    stations : array_like (n,), optional
        from 0 to 1 along the axis, by default evenly spaced.  A position given twice makes a step.
    panel : float
        length (m) that no side of a panel should exceed by much
    twist : float
        angle (rad) of a rectangular member around its axis.  Without it, the first side lies in the vertical plane through the axis,
        or along x for a vertical member.
    lid : bool
        also cover the water plane inside a member that goes through the surface

    A circle becomes a polygon of the same area.
    """

    def __init__(self, ends, size, stations=None, panel=2.0, twist=0.0, lid=False):
        self.ends, self.size = np.array(ends, float), np.array(size, float)
        n = len(self.size)
        self.stations = np.linspace(0, 1, n) if stations is None else np.array(stations, float)
        if self.ends.shape != (2, 3) or self.size.ndim not in (1, 2) or n < 2 or self.stations.shape != (n,):
            raise ValueError("a member needs ends (2, 3), and sizes and stations for at least two positions")
        if self.stations[0] != 0 or self.stations[-1] != 1 or np.any(np.diff(self.stations) < 0) or np.any(self.size <= 0):
            raise ValueError("stations must go from 0 to 1, and sizes must be positive")
        if self.ends[:, 2].min() >= 0:
            raise ValueError("the member is above the water")
        self.round = self.size.ndim == 1
        axis = self.ends[1] - self.ends[0]
        length = np.linalg.norm(axis)
        self._first = 1 if self.ends[0, 2] > self.ends[1, 2] else 0  # start from the lower end
        # direction of the first side, which later follows the axis
        e = axis / length
        flat = np.hypot(e[0], e[1])
        side = np.array([e[2] * e[0] / flat, e[2] * e[1] / flat, -flat]) if flat > 1e-9 else np.array([1.0, 0.0, 0.0])
        self._side = np.cos(twist) * side + np.sin(twist) * np.cross(e, side)
        count = lambda x: max(int(np.ceil(x / panel - 1e-9)), 1)
        if self.round:
            around = max(4 * int(np.ceil(np.pi * self.size.max() / panel / 4 - 1e-9)), 8)
            a = 2 * np.pi * np.arange(around) / around
            self._shape = np.sqrt(np.pi / (0.5 * around * np.sin(2 * np.pi / around))) * 0.5 * np.stack([np.cos(a), np.sin(a)], 1)
            corners = 0.5 * np.array([1.0, 1.0])
        else:
            k = [np.linspace(-0.5, 0.5, count(x) + 1)[:-1] for x in self.size.max(0)]
            h = [np.full(len(x), 0.5) for x in k]
            self._shape = np.concatenate([np.stack(p, 1) for p in ((k[0], -h[0]), (h[1], k[1]), (-k[0], h[0]), (-h[1], -k[1]))])
            corners = np.array([0.5, 0.5])
        self._around = len(self._shape)
        self._rows, self._cut = None, None
        # The profile goes from the center of one end over the stations to the center of the other.
        z = self._profile(self.ends, self.size)[..., 2]
        wet = z < -1e-6 * length
        whole = wet.all(1)
        dry = ~wet.any(1)
        top = int(np.argmin(whole)) if not whole.all() else len(z)
        if not whole[0] or (top < len(z) and not (dry[top:].all() and top <= n)):
            raise ValueError("the water surface must cut the member between two stations, all around, and not through its end")
        self._cut = top if top < len(z) else None
        points = self._nodes(self.ends, self.size)[0]
        steps = np.linalg.norm(np.diff(points, axis=0), axis=2).max(1)
        self._divisions = [count(x) if x > 1e-9 * length else 0 for x in steps]
        self._lid = lid and self._cut is not None
        self._lid_divisions = count(np.max(corners * np.max(np.atleast_2d(self.size.T).T, 0)))
        self._flip = False
        v = self._corners(self.ends, self.size)
        body = v[: len(v) - self._lid_divisions * self._around] if self._lid else v
        self._flip = np.sum(body.mean(1) * np.cross(body[:, 2] - body[:, 0], body[:, 3] - body[:, 1])) < 0
        self.vertices = self._corners(self.ends, self.size)
        self.lid = np.arange(len(v)) >= len(body)

    def _profile(self, ends, size):
        """Points (position on the profile, around, 3)."""
        a, b = (ends[1], ends[0]) if self._first else (ends[0], ends[1])
        d = b - a
        e = (ends[1] - ends[0]) / np.sqrt(np.sum((ends[1] - ends[0]) ** 2))
        u = self._side - (self._side @ e) * e
        u = u / np.sqrt(np.sum(u**2))
        w = np.cross(e, u)
        s, size = (1 - self.stations[::-1], size[::-1]) if self._first else (self.stations, size)
        sides = size[:, None] * np.ones(2) if self.round else size
        s = np.concatenate([[0.0], s, [1.0]])
        sides = np.concatenate([np.zeros((1, 2)), sides, np.zeros((1, 2))])
        offset = np.einsum("ka,ja,ax->kjx", sides, self._shape, np.stack([u, w]))
        return a + s[:, None, None] * d + offset

    def _nodes(self, ends, size):
        """Points of the profile up to the water surface, and whether the last one lies on it."""
        p = self._profile(ends, size)
        if self._cut is None:
            return p, False
        k = self._cut
        below, above = p[k - 1], p[k]
        if np.any(below[:, 2].real >= 0) or np.any(above[:, 2].real <= 0):
            raise ValueError("a station of the member has moved through the water surface")
        t = below[:, 2] / (below[:, 2] - above[:, 2])
        water = below + t[:, None] * (above - below)
        water[:, 2] = 0
        return np.concatenate([p[:k], water[None]]), True

    def _corners(self, ends, size):
        p, open_ = self._nodes(ends, size)
        rows = [p[:1]]
        for a, b, n in zip(p[:-1], p[1:], self._divisions):
            if n:
                t = (np.arange(1, n + 1) / n)[:, None, None]
                rows.append(a + t * (b - a))
        rows = np.concatenate(rows)
        strips = [(rows[:-1], rows[1:])]
        if self._lid:
            t = (np.arange(self._lid_divisions + 1) / self._lid_divisions)[:, None, None]
            cover = p[-1] + t * (p[-1].mean(0) - p[-1])
            # the normal of the lid has no influence on the results
            strips.append((cover[:-1], cover[1:]))
        out = []
        for a, b in strips:
            turn = lambda x: np.roll(x, -1, axis=1)
            q = np.stack([a, turn(a), turn(b), b], 2).reshape(-1, 4, 3)
            out.append(q[:, ::-1] if self._flip else q)
        return np.concatenate(out)

    def set(self, ends=None, size=None):
        """Change the design, with the same panels."""
        ends = self.ends if ends is None else np.array(ends, float).reshape(2, 3)
        size = self.size if size is None else np.array(size, float).reshape(self.size.shape)
        self.vertices = self._corners(ends, size)
        self.ends, self.size = ends, size

    def reverse(self, vertices):
        """Derivatives with respect to `ends` and `size` of a function with derivatives (..., n, 4, 3) by the vertices."""
        w = np.asarray(vertices)
        lead = w.shape[:-3]
        w = w.reshape(-1, self.vertices.size)
        out = []
        for name in ("ends", "size"):
            x = getattr(self, name)
            g = np.empty((len(w), x.size))
            for i in range(x.size):
                y = {"ends": self.ends.astype(complex), "size": self.size.astype(complex)}
                y[name].flat[i] += 1e-30j
                g[:, i] = w @ self._corners(**y).imag.ravel() / 1e-30
            out.append(g.reshape(lead + x.shape))
        return tuple(out)


class Body:
    """Several members together.  They may touch but should not overlap: each is meshed as if it were alone."""

    def __init__(self, members):
        self.members = list(members)

    @property
    def vertices(self):
        return np.concatenate([m.vertices for m in self.members])

    @property
    def lid(self):
        """Which panels cover the water plane."""
        return np.concatenate([m.lid for m in self.members])

    def reverse(self, vertices):
        """For each member the result of `Member.reverse`."""
        cuts = np.cumsum([len(m.vertices) for m in self.members])[:-1]
        return [m.reverse(w) for m, w in zip(self.members, np.split(np.asarray(vertices), cuts, axis=-3))]
