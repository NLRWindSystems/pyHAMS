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

    @property
    def nodes(self):
        """Points of the polygons around the member at its stations (position, around, 3), up to the water surface."""
        return self._nodes(self.ends, self.size)[0]

    def solids(self):
        """Convex parts of the member, each a list of planes.  A plane is three of the `nodes`, as indices, such that their normal points outward."""
        p = self.nodes
        count, around = p.shape[:2]
        length = np.linalg.norm(self.ends[1] - self.ends[0])
        at = lambda k, i: k * around + i % around
        points = p.reshape(-1, 3)
        out = []
        for k in range(1, count - 1 if self._cut is None else count):
            if k + 1 >= count or (self._cut is None and k + 1 == count - 1):
                break
            low, high = p[k], p[k + 1]
            if np.linalg.norm(high.mean(0) - low.mean(0)) < 1e-9 * length:
                continue  # a step of the size
            middle = 0.5 * (low.mean(0) + high.mean(0))
            planes, normals = [], []
            j = around // 3
            candidates = [(at(k, i), at(k, i + 1), at(k + 1, i)) for i in range(around)] + [(at(k, 0), at(k, j), at(k, 2 * j))]
            if self._cut is None or k + 1 < count - 1:
                candidates.append((at(k + 1, 0), at(k + 1, j), at(k + 1, 2 * j)))
            for a, b, c in candidates:
                n = np.cross(points[b] - points[a], points[c] - points[a])
                n = n / np.linalg.norm(n)
                if n @ (points[a] - middle) < 0:
                    b, c, n = c, b, -n
                if all(n @ m < 1 - 1e-9 for m in normals):  # the sides of a rectangle have several points
                    planes.append((a, b, c))
                    normals.append(n)
            out.append(planes)
        return out

    def reverse(self, vertices, nodes=None):
        """Derivatives with respect to `ends` and `size` of a function with derivatives (..., n, 4, 3) by the vertices, and optionally by the `nodes`."""
        w = np.asarray(vertices)
        lead = w.shape[:-3]
        w = w.reshape(-1, self.vertices.size)
        if nodes is not None:
            w = np.concatenate([w, np.reshape(nodes, (len(w), -1))], 1)
        out = []
        for name in ("ends", "size"):
            x = getattr(self, name)
            g = np.empty((len(w), x.size))
            for i in range(x.size):
                y = {"ends": self.ends.astype(complex), "size": self.size.astype(complex)}
                y[name].flat[i] += 1e-30j
                moved = self._corners(**y).imag.ravel()
                if nodes is not None:
                    moved = np.concatenate([moved, self._nodes(**y)[0].imag.ravel()])
                g[:, i] = w @ moved / 1e-30
            out.append(g.reshape(lead + x.shape))
        return tuple(out)


class Body:
    """Several members together.

    Parameters
    ----------
    members : list of Member
    union : bool
        remove the surface of each member that lies inside of another one, so that the mesh is the surface of all of them together.  Panels are cut
        exactly at the joints.  Ends should reach well into the member they join: a flat end that only touches a round one leaves a gap.
        Without it, each member is meshed as if it were alone; then they must not overlap.

    tolerance : float
        corners closer (m) to the surface of another member count as lying on it.  So two faces at the same level stay that way in a small change of the design,
        and there are no very thin panels

    After a change of the members with `Member.set` the panels are cut anew.  The derivatives leave out that this can change their number.
    """

    def __init__(self, members, union=False, tolerance=0.005):
        self.members, self.union, self.tolerance = list(members), union, tolerance
        self._design = None

    # The points are first all corners of all members, then all of their nodes, then the points made by cutting.
    def _start(self):
        return np.concatenate([m.vertices.reshape(-1, 3) for m in self.members] + [m.nodes.reshape(-1, 3) for m in self.members])

    def _cut(self):
        points = list(self._start())
        self._cuts = []  # (corner a, corner b, plane): the new point is where the line from a to b meets the plane
        corner = np.cumsum([0] + [4 * len(m.vertices) for m in self.members])
        node = corner[-1] + np.cumsum([0] + [m.nodes.shape[0] * m.nodes.shape[1] for m in self.members])
        solids = []
        for i, m in enumerate(self.members):
            for planes in m.solids():
                planes = [tuple(int(node[i] + k) for k in p) for p in planes]
                used = np.array([points[k] for p in planes for k in p])
                solids.append((i, planes, [_plane(*(points[k] for k in p)) for p in planes], used.min(0), used.max(0)))
        panels, lid = [], []
        for i, m in enumerate(self.members):
            for j in range(len(m.vertices)):
                first = int(corner[i]) + 4 * j
                polygon = [first + k for k in range(4)]
                polygon = [a for k, a in enumerate(polygon) if np.linalg.norm(points[a] - points[polygon[k - 1]]) > 1e-9]
                pieces = [polygon]
                x = np.array([points[a] for a in polygon])
                for o, planes, normals, low, high in solids:
                    if o != i and np.all(x.min(0) < high + self.tolerance) and np.all(x.max(0) > low - self.tolerance):
                        pieces = [q for p in pieces for q in self._outside(points, p, planes, normals, o < i)]
                area = _area(points, polygon)
                for p in pieces:
                    if _area(points, p) < 1e-6 * area:
                        continue
                    for k in range(1, len(p) - 1, 2):  # into quadrilaterals, and at most one triangle
                        q = [p[0], p[k], p[k + 1], p[min(k + 2, len(p) - 1)]]
                        if _area(points, q) > 1e-9 * area:
                            panels.append(q)
                            lid.append(m.lid[j])
        self._panels, self._lid = np.array(panels), np.array(lid, bool)

    def _outside(self, points, polygon, planes, normals, second):
        """Convex parts of a convex polygon outside of a convex solid.  If they share a surface, that of the first member stays."""
        out, inside, made, eps = [], polygon, len(self._cuts), self.tolerance
        for plane, (n, origin) in zip(planes, normals):
            d = np.array([(points[a] - origin) @ n for a in inside])
            if np.all(np.abs(d) < eps):
                if _normal(points, polygon) @ n > 0 and not second:
                    out.append(inside)
                    break
                continue
            if np.all(d < eps):
                continue
            if np.all(d > -eps):
                out.append(inside)
                break
            sides = ([], [])  # in and out
            for k, a in enumerate(inside):
                b, da, db = inside[k - 1], d[k], d[k - 1]
                if (da >= eps and db <= -eps) or (da <= -eps and db >= eps):
                    a0, b0 = min(a, b), max(a, b)
                    key = (a0, b0, plane)
                    if key not in self._cuts[made:]:
                        self._cuts.append(key)
                        points.append(_meet(points, *key)[0])
                    new = len(points) - len(self._cuts) + self._cuts.index(key, made)
                    sides[0].append(new)
                    sides[1].append(new)
                if da < eps:
                    sides[0].append(a)
                if da > -eps:
                    sides[1].append(a)
            out.append(sides[1])
            inside = sides[0]
        else:
            return out
        # nothing lies inside: keep the polygon in one piece
        del points[len(points) - (len(self._cuts) - made):]
        del self._cuts[made:]
        return [polygon]

    def _points(self):
        design = np.concatenate([np.concatenate([m.ends.ravel(), m.size.ravel()]) for m in self.members])
        if self._design is None or not np.array_equal(design, self._design):
            self._cut()
            self._design = design
        points = self._start()
        n = len(points)
        points = np.concatenate([points, np.zeros((len(self._cuts), 3))])
        for i, key in enumerate(self._cuts):
            points[n + i] = _meet(points, *key)[0]
        return points

    @property
    def vertices(self):
        if self.union:
            points = self._points()  # sets the panels
            return points[self._panels]
        return np.concatenate([m.vertices for m in self.members])

    @property
    def lid(self):
        """Which panels cover the water plane."""
        if self.union:
            self._points()
            return self._lid
        return np.concatenate([m.lid for m in self.members])

    def reverse(self, vertices):
        """For each member the result of `Member.reverse`."""
        w = np.asarray(vertices, float)
        cuts = np.cumsum([len(m.vertices) for m in self.members])
        if not self.union:
            return [m.reverse(w) for m, w in zip(self.members, np.split(w, cuts[:-1], axis=-3))]
        lead = w.shape[:-3]
        w = w.reshape((-1,) + w.shape[-3:])
        points = self._points()
        if w.shape[1] != len(self._panels):
            raise ValueError("the weights are for another number of panels: the members have changed")
        bar = np.zeros((len(points), len(w), 3))
        np.add.at(bar, self._panels, np.moveaxis(w, 0, 2))
        n = len(points) - len(self._cuts)
        for i in range(len(self._cuts) - 1, -1, -1):
            g = bar[n + i]
            a, b, (p, q, r) = self._cuts[i]
            _, t, normal, da, db = _meet(points, a, b, (p, q, r))
            along = g @ (points[b] - points[a]) / (da - db) ** 2
            by_a, by_b = -db * along, da * along  # weights of the distances of a and b from the plane
            bar[a] += (1 - t) * g + by_a[:, None] * normal
            bar[b] += t * g + by_b[:, None] * normal
            by_normal = by_a[:, None] * (points[a] - points[p]) + by_b[:, None] * (points[b] - points[p])
            u, v = np.cross(points[r] - points[p], by_normal), np.cross(by_normal, points[q] - points[p])
            bar[q] += u
            bar[r] += v
            bar[p] -= u + v + (by_a + by_b)[:, None] * normal
        out, node = [], 4 * cuts[-1]
        for m, end in zip(self.members, cuts):
            count = m.nodes.shape[0] * m.nodes.shape[1]
            corners = np.moveaxis(bar[4 * (end - len(m.vertices)):4 * end], 1, 0).reshape(lead + m.vertices.shape)
            out.append(m.reverse(corners, np.moveaxis(bar[node:node + count], 1, 0)))
            node += count
        return out


def _normal(points, polygon):
    x = np.array([points[a] for a in polygon])
    return 0.5 * np.cross(x - x[0], np.roll(x, -1, axis=0) - x[0]).sum(0)


def _area(points, polygon):
    return np.linalg.norm(_normal(points, polygon))


def _plane(a, b, c):
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n), a


def _meet(points, a, b, plane):
    """Where the line from a to b meets a plane, its position on the line, the normal, and the distances of a and b times its length."""
    p, q, r = (points[k] for k in plane)
    n = np.cross(q - p, r - p)
    da, db = (points[a] - p) @ n, (points[b] - p) @ n
    t = da / (da - db)
    return points[a] + t * (points[b] - points[a]), t, n, da, db
