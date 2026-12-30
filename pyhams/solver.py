"""Radiation and diffraction of waves by a fixed or floating body, by the panel method, with derivatives.

The time factor is exp(-i w t) and waves travel in the direction (cos beta, sin beta). For each unit motion j the
potential phi_j on the wetted surface solves

    (2 pi - D) phi_j = -S (d phi_j / dn),

with the normal n pointing into the water, and matrices S and D of the Green function and its normal derivative. Then

    A + i B / w = -rho integral phi_j n_i dS ,
    X_i = -i w rho integral (phi_I n_i - phi_i d phi_I / dn) dS ,

where phi_I belongs to a wave of unit amplitude, so that no diffraction problem has to be solved.

Far away, waves that leave the body in the direction theta have the amplitude sqrt(2 / (pi k r)) |s(theta)| for an incident wave of 1 m. Their
`Solution.scattering` and `Solution.radiation` give the mean drift force, see `Solution.drift`.
"""
import os
import warnings

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from . import _core
from .depth import grid_tables, wave_number
from .tables import FAR, NEAR, STEP, STEP_C, STEP_D, bessel_table, wave_tables

# odd (1) or even (0) about x = 0 and y = 0: surge, sway, heave, roll, pitch, yaw
_ODD_X = (1, 0, 0, 0, 1, 1)
_ODD_Y = (0, 1, 0, 1, 0, 1)


class Solution:
    """Results at each frequency: `added_mass`, `damping` (nw, 6, 6) and `excitation` (nw, headings, 6), complex.

    If the directions `far` (rad) are given to `Solver.solve`, also the waves that leave the body, as s in sqrt(2 / (pi k r)) exp(i (k r - pi / 4)) s
    times the potential of the incident wave at the origin: `scattering` (nw, headings, far) by the fixed body, and `radiation` (nw, far, 6) for motions of 1 m or rad.
    """

    def __init__(self, solver, omega, headings, far=()):
        self.solver, self.omega, self.headings, self.far = solver, omega, headings, np.asarray(far, float)
        self.scattering = np.zeros((len(omega), len(headings), len(self.far)), complex)
        self.radiation = np.zeros((len(omega), len(self.far), 6), complex)
        self.added_mass = np.zeros((len(omega), 6, 6))
        self.damping = np.zeros((len(omega), 6, 6))
        self.excitation = np.zeros((len(omega), len(headings), 6), complex)
        self._parts = []

    def drift(self, motions=None):
        """Mean horizontal force (nw, headings, 2) in regular waves of 1 m amplitude, by the balance of momentum far from the body.

        motions: (nw, headings, 6), complex, of the body for these waves; by default it is fixed.  The directions `far` must be distributed evenly
        over the circle.
        """
        if len(self.far) < 3 or not np.allclose(np.diff(self.far), 2 * np.pi / len(self.far)):
            raise ValueError("the drift needs evenly distributed directions far")
        s = self.scattering if motions is None else self.scattering + np.einsum("wtj,whj->wht", self.radiation, motions)
        towards = np.stack((np.cos(self.far), np.sin(self.far)), 1)
        # the direction of the incident wave, by Fourier interpolation
        n = len(self.far)
        orders = np.arange(-((n - 1) // 2), (n - 1) // 2 + 1)
        at = np.exp(1j * orders * (self.headings[:, None, None] - self.far[:, None])).sum(-1) / n
        ahead = np.einsum("wht,ht->wh", s, at)
        k, factor = np.array([self.solver._momentum(w) for w in self.omega]).T
        out = -4 * ahead.real[..., None] * np.stack((np.cos(self.headings), np.sin(self.headings)), 1)
        out = out - 4 / n * (abs(s) ** 2) @ towards
        return out * (factor / k)[:, None, None]

    def reverse(self, added_mass=None, damping=None, excitation=None, scattering=None, radiation=None):
        """Derivatives of J = sum(added_mass * A) + sum(damping * B) + Re sum(conj(excitation) * X), and in the same way for scattering and radiation.

        The weights have the shapes of the results, with an optional first axis for several functions J at once.
        Returns those with respect to the vertices, (n, 4, 3), and to the frequencies, (nw,), after the same first axis.
        """
        given = [(added_mass, self.added_mass), (damping, self.damping), (excitation, self.excitation),
                 (scattering, self.scattering), (radiation, self.radiation)]
        extra = {np.ndim(w) - r.ndim for w, r in given if w is not None}
        if len(extra) != 1 or not extra <= {0, 1}:
            raise ValueError("give at least one set of weights, all with or all without an axis for the functions")
        single = extra == {0}
        m = 1 if single else next(len(w) for w, _ in given if w is not None)
        a, b, x, s, r = (np.zeros((m,) + r.shape) if w is None else np.asarray(w).reshape((m,) + r.shape) for w, r in given)
        dv, dw = self.solver._reverse(self, a, b, np.conj(x), np.conj(s), np.conj(r))
        return (dv[0], dw[0]) if single else (dv, dw)


class Solver:
    """Panel method for one body.

    Parameters
    ----------
    vertices : array_like (n, 4, 3)
        corners (m) of the panels below the water, z = 0 at the surface, counterclockwise when seen from the water.
        A triangle repeats a corner.
    lid : array_like of bool (n), optional
        panels that do not belong to the body but cover the water plane inside it.  They remove the irregular frequencies.
    xsym, ysym : bool
        the body also has the mirror image of the panels in the plane x = 0, y = 0
    center : array_like (3)
        point about which the body turns and moments are taken
    depth : float
        of the water (m)
    rho, g : float
        density of water (kg/m^3), gravity (m/s^2)
    threads : int
        by default the number of processors
    """

    def __init__(self, vertices, xsym=False, ysym=False, lid=None, center=(0.0, 0.0, 0.0), depth=np.inf, rho=1025.0, g=9.80665, threads=None):
        self.vertices = np.ascontiguousarray(vertices, float)
        if self.vertices.ndim != 3 or self.vertices.shape[1:] != (4, 3):
            raise ValueError("vertices must have the shape (n, 4, 3)")
        if self.vertices[..., 2].max() > 1e-9:
            raise ValueError("panels must lie below the water surface")
        self.lid = np.zeros(len(self.vertices), bool) if lid is None else np.asarray(lid, bool)
        if self.lid.shape != self.vertices.shape[:1]:
            raise ValueError("lid must have a value for each panel")
        if np.any(np.abs(self.vertices[self.lid][..., 2]) > 1e-9):
            raise ValueError("the lid must lie at z = 0")
        self.xsym, self.ysym, self.rho, self.g = bool(xsym), bool(ysym), rho, g
        self.center = np.array(center, float)
        if (xsym and self.center[0]) or (ysym and self.center[1]):
            raise ValueError("center must lie in the planes of symmetry")
        self.depth = float(depth)
        if -self.vertices[..., 2].min() > self.depth * (1 + 1e-9):
            raise ValueError("the body reaches below the seabed")
        self.levels = [0.0] + ([-self.depth] if np.isfinite(self.depth) else [])
        self.threads = threads or os.cpu_count() or 1
        self.mesh = _core.Mesh(self.vertices, self.xsym, self.ysym)
        self.images = [(1, 1)] + [(-1, 1)] * self.xsym
        if ysym:
            self.images += [(x, -1) for x, _ in self.images]
        self.classes = self.mesh.classes
        self.sign = np.array([[(-1 if x < 0 and self._odd(c)[0] else 1) * (-1 if y < 0 and self._odd(c)[1] else 1) for x, y in self.images]
                              for c in range(self.classes)])  # [class, image]
        self.modes = [[j for j in range(6) if self._class(j) == c] for c in range(self.classes)]
        shapes = self.mesh.shapes()
        self.c, self.N = shapes[:, 0], shapes[:, 1]
        self.area = np.linalg.norm(self.N, axis=1)
        self.body = np.where(self.lid, 0.0, 1.0)[:, None]
        # each motion along the area vector
        self.a = self.body * np.concatenate([self.N, np.cross(self.c - self.center, self.N)], 1)
        # The area vectors of a closed body add up to nothing horizontally.  In a plane of symmetry this cannot be seen.
        total = np.abs(self.a[:, :2].sum(0)) * [not xsym, not ysym]
        if np.any(total > 1e-2 * self.area[~self.lid].sum()) or self.volume <= 0:
            warnings.warn("the mesh is not closed, or its panels are not all counterclockwise when seen from the water", stacklevel=2)
        self.diagonal = np.where(self.lid, -4 * np.pi, 2 * np.pi)
        self._rankine = None

    def _class(self, j):
        return (_ODD_X[j] if self.xsym else 0) + (2 if self.xsym else 1) * (_ODD_Y[j] if self.ysym else 0)

    def _odd(self, c):
        return (c % 2 if self.xsym else 0), ((c // 2 if self.xsym else c) if self.ysym else 0)

    @property
    def volume(self):
        """Displaced volume (m^3)."""
        return len(self.images) * float(self.c[:, 2] @ self.a[:, 2])

    def _tables(self, K):
        largest = self.reach * K if np.isfinite(K) else 0.0
        return (*wave_tables(), bessel_table(largest + 1), [NEAR, FAR, STEP, STEP_D, STEP_C])

    @property
    def reach(self):
        """No two points of the body are farther apart horizontally."""
        return 2 * np.hypot(*np.abs(self.vertices[..., :2]).max((0, 1)))

    def _wave(self, K, weights=None):
        """The part of S and D that changes with frequency; with weights, its derivatives."""
        reverse = weights is not None
        name = ("deep" if np.isinf(self.depth) else "finite") + ("_reverse" if reverse else "")
        tables = self._tables(K)
        if np.isfinite(self.depth):
            grids, numbers = grid_tables(K, self.depth, self.reach, -self.vertices[..., 2].min(), reverse and np.isfinite(K))
            if reverse and np.isinf(K):
                grids = [np.concatenate([x, np.zeros(x.shape[:2] + (3,))], -1) for x in grids]
            tables += (*grids, list(numbers))
        return getattr(self.mesh, name)(K, *tables, *(weights or ()), self.threads)

    def _matrices(self, omega):
        """S and D for each class."""
        if self._rankine is None:
            self._rankine = self.mesh.rankine(self.levels, self.threads)
        signs = self._signs(omega)
        S, D = (np.tensordot(signs, x, 1) for x in self._rankine)
        K = omega**2 / self.g
        if omega != 0 and (np.isfinite(omega) or np.isfinite(self.depth)):
            Sw, Dw = self._wave(K)
            S, D = (S + Sw.real, D + Dw.real) if np.isinf(omega) else (S + Sw, D + Dw)
        # on the lid dG/dn = K G; without waves it is not needed
        D[:, :, self.lid] = K * S[:, :, self.lid] if np.isfinite(omega) else 0.0
        return S, D

    def _signs(self, omega):
        """Of 1/r and of its images in the surface and the seabed."""
        return np.array([1.0, -1.0 if np.isinf(omega) else 1.0] + [1.0] * (len(self.levels) - 1))

    def _incident(self, K, heading):
        """The wave i w phi_I / g at all images of the panels, (image, n), and its derivatives divided by itself, (3, n)."""
        cb, sb = np.cos(heading), np.sin(heading)
        xy = np.array([x * self.c[:, 0] * cb + y * self.c[:, 1] * sb for x, y in self.images])
        k = wave_number(K, self.depth) if np.isfinite(self.depth) else K
        f, t, _, _ = self._profile(K, k)
        return f * np.exp(1j * k * xy), k * np.array([1j * cb * np.ones_like(t), 1j * sb * np.ones_like(t), t])

    def _profile(self, K, k):
        """cosh(k (z + h)) / cosh(k h), tanh(k (z + h)), derivative of the logarithm of the first by k at fixed z, and dk/dK."""
        z, h = self.c[:, 2], self.depth
        if np.isinf(h):
            return np.exp(k * z), np.ones_like(z), z, 1.0
        e, b = np.exp(-2 * k * (z + h)), np.exp(-2 * k * h)
        t, tb = (1 - e) / (1 + e), (1 - b) / (1 + b)
        return np.exp(k * z) * (1 + e) / (1 + b), t, (z + h) * t - h * tb, 1 / (tb + k * h * (1 - tb * tb))

    def _project(self, K, heading):
        """Parts of -i w phi_I, and of its flux through each panel, in each class, (class, n)."""
        f, k = self._incident(K, heading)
        flux = f * self.body[:, 0] * np.array([x * k[0] * self.N[:, 0] + y * k[1] * self.N[:, 1] + k[2] * self.N[:, 2] for x, y in self.images])
        return -self.g * self.sign @ f / self.classes, -self.g * self.sign @ flux / self.classes

    def _momentum(self, w):
        """Wave number, and mean flux of momentum of a wave of 1 m amplitude, per width: density * g / 2 * group velocity / phase velocity."""
        k = wave_number(w**2 / self.g, self.depth) if np.isfinite(self.depth) else w**2 / self.g
        ratio = 0.5 if np.isinf(self.depth) else 0.5 + 2 * k * self.depth * np.exp(-2 * k * self.depth) / -np.expm1(-4 * k * self.depth)
        return k, 0.5 * self.rho * self.g * ratio

    def _far(self, w):
        """Factor of the scattering, for that of the radiation it is times w^2 / rho."""
        k, flux = self._momentum(w)
        group = 2 * flux / (self.rho * self.g)
        return 1j * k / (4 * self.g**2 * group * (np.tanh(k * self.depth) if np.isfinite(self.depth) else 1.0))

    def solve(self, omega, headings=(0.0,), far=()):
        """Solve for angular frequencies (rad/s), which may include 0 and inf, and wave headings (rad).  far: directions (rad) for the waves that leave the body."""
        if np.any(np.asarray(omega) == 0) and np.isfinite(self.depth):
            raise ValueError("in water of finite depth the added mass in heave has no limit at zero frequency; use a small one")
        omega, headings = np.atleast_1d(np.asarray(omega, float)), np.atleast_1d(np.asarray(headings, float))
        out = Solution(self, omega, headings, far)
        velocity = self.a / self.area[:, None]
        n, m = len(self.c), self.classes
        index = np.arange(n)
        for i, w in enumerate(omega):
            limit = w == 0 or np.isinf(w)
            S, D = self._matrices(w)
            waves = [] if limit else [self._project(w**2 / self.g, b) for b in headings]
            leaving = [] if limit else [self._project(w**2 / self.g, b + np.pi) for b in out.far]
            factor = self._far(w) if len(leaving) else 0.0
            parts = []
            for c, modes in enumerate(self.modes):
                if not modes and not leaving:
                    parts.append(None)
                    continue
                M = -D[c]
                M[index, index] += self.diagonal
                lu = lu_factor(M.T, overwrite_a=True, check_finite=False)  # M.T is in the order of LAPACK
                phi = lu_solve(lu, -S[c] @ velocity[:, modes], trans=1, check_finite=False)
                Z = -self.rho * m * self.a[:, modes].T @ phi
                out.added_mass[i][np.ix_(modes, modes)] = Z.real
                if not limit:
                    out.damping[i][np.ix_(modes, modes)] = w * Z.imag
                for h, (wave, flux) in enumerate(waves):
                    out.excitation[i, h, modes] = self.rho * m * (wave[c] @ self.a[:, modes] - flux[c] @ phi)
                scattered = None
                if leaving:
                    inflow = np.reshape([flux[c] for _, flux in waves], (-1, n)).T / self.area[:, None]
                    scattered = lu_solve(lu, S[c] @ inflow, trans=1, check_finite=False)
                    for t, (wave, flux) in enumerate(leaving):
                        out.radiation[i, t, modes] = factor * w**2 * m * (wave[c] @ self.a[:, modes] - flux[c] @ phi)
                        out.scattering[i, :, t] += factor * m * (flux[c] @ scattered + wave[c] @ (inflow * self.area[:, None]))
                parts.append((lu, S[c], phi, scattered))
            out._parts.append(parts)
        return out

    def _reverse(self, sol, a_bar, b_bar, x_bar, s_bar, r_bar):
        F, n, m = len(a_bar), len(self.c), self.classes
        velocity = self.a / self.area[:, None]
        # The weights of S and D are products of a few columns: lam (n, functions, k) times those of the sources (n, k).  Those of 1/r are for all frequencies
        # at once: {frequency is infinite: [class: (lam, sources of S, sources of D)]}
        rankine = {False: [[] for _ in range(m)], True: [[] for _ in range(m)]}
        vertices, d_omega = np.zeros((F, n, 4, 3)), np.zeros((F, len(sol.omega)))
        va, cb, Nb = np.zeros((F, n, 6)), np.zeros((F, n, 3)), np.zeros((F, n, 3))  # adjoints of velocity * area, c and N
        vb = np.zeros((F, n, 6))
        area_bar = np.zeros((F, n))
        for i, w in enumerate(sol.omega):
            limit = w == 0 or np.isinf(w)
            K = w**2 / self.g
            waves = [] if limit else [self._project(K, b) for b in sol.headings]
            far = not limit and len(sol.far) > 0 and (np.any(s_bar) or np.any(r_bar))
            leaving = [self._project(K, b + np.pi) for b in sol.far] if far else []
            if far:
                factor = self._far(w)
                step = 1e-5 * w
                slope = (self._far(w + step) - self._far(w - step)) / (2 * step * factor)
                d_omega[:, i] += np.real(np.sum(s_bar[:, i] * sol.scattering[i], (1, 2)) * slope + np.sum(r_bar[:, i] * sol.radiation[i], (1, 2)) * (slope + 2 / w))
            W = a_bar[:, i] - (0 if limit else 1j * w * b_bar[:, i])
            waving = not limit or (np.isinf(w) and np.isfinite(self.depth))
            wS, wD = (np.zeros((F, m, n, n) if waving else 0, complex) for _ in range(2))
            for c, modes in enumerate(self.modes):
                if not modes and not far:
                    continue
                lu, S, phi, scattered = sol._parts[i][c]
                w_c = W[np.ix_(range(F), modes, modes)]  # (F, force, motion)
                if not limit:
                    Z = -self.rho * m * self.a[:, modes].T @ phi
                    d_omega[:, i] += np.sum(b_bar[:, i][np.ix_(range(F), modes, modes)] * Z.imag, (1, 2))
                va[:, :, modes] += np.real(-self.rho * m * np.einsum("nj,fij->fni", phi, w_c))
                psi = -self.rho * m * np.einsum("ni,fij->fnj", self.a[:, modes], w_c)
                for h, (wave, flux) in enumerate(waves):
                    wx = x_bar[:, i, h][:, modes]
                    psi = psi - self.rho * m * flux[c][:, None] * wx[:, None, :]
                    va[:, :, modes] += np.real(self.rho * m * wave[c][:, None] * wx[:, None, :])
                    self._incident_reverse(K, sol.headings[h], c, self.rho * m * wx @ self.a[:, modes].T, -self.rho * m * wx @ (self.body * phi).T,
                                           cb, Nb, d_omega[:, i], 2 * w / self.g)
                motion, potential = velocity[:, modes], phi
                if far:
                    # radiated waves are like the excitation, and the scattered ones need the potential of the diffraction
                    inflow = np.reshape([flux[c] for _, flux in waves], (-1, n)).T / self.area[:, None]
                    given = np.zeros((F, n, len(waves)), complex)
                    more = np.zeros((F, n, len(waves)), complex)
                    for t, (wave, flux) in enumerate(leaving):
                        wr, ws = factor * w**2 * m * r_bar[:, i, t][:, modes], factor * m * s_bar[:, i, :, t]
                        psi = psi - flux[c][:, None] * wr[:, None, :]
                        va[:, :, modes] += np.real(wave[c][:, None] * wr[:, None, :])
                        given += flux[c][:, None] * ws[:, None, :]
                        more += wave[c][:, None] * ws[:, None, :]
                        self._incident_reverse(K, sol.far[t] + np.pi, c, wr @ self.a[:, modes].T + ws @ (inflow * self.area[:, None]).T,
                                               -wr @ (self.body * phi).T + ws @ (self.body * scattered).T, cb, Nb, d_omega[:, i], 2 * w / self.g)
                    psi = np.concatenate((psi, given), 2)
                    motion, potential = np.concatenate((motion, -inflow), 1), np.concatenate((phi, scattered), 1)
                k = psi.shape[2]
                lam = lu_solve(lu, np.moveaxis(psi, 0, 1).reshape(n, F * k), check_finite=False).reshape(n, F, k)
                # the columns of the lid in D are K S
                of_D = potential * self.body
                of_S = -motion if limit else -motion + K * (potential - of_D)
                rankine[bool(np.isinf(w))][c].append((lam, of_S, of_D))
                for f in range(F):
                    if waving:
                        wS[f, c], wD[f, c] = lam[:, f] @ of_S.T, lam[:, f] @ of_D.T
                    if not limit:
                        d_omega[f, i] += 2 * w / self.g * np.sum((S[:, self.lid].T @ lam[:, f]) * potential[self.lid]).real
                    back = S.T @ lam[:, f]
                    vb[f][:, modes] -= np.real(back[:, :len(modes)])
                    if far:  # the inflow is the flux of the wave over the area
                        x = self.body * back[:, len(modes):] / self.area[:, None]
                        area_bar[f] -= np.real(np.sum(x * inflow, 1))
                        x += self.body * more[f]
                        for h, b in enumerate(sol.headings):
                            self._incident_reverse(K, b, c, np.zeros((1, n)), x[None, :, h], cb[f:f + 1], Nb[f:f + 1], d_omega[f:f + 1, i], 2 * w / self.g)
            if waving:
                dv, dK = self._wave(K, (wS, wD))
                vertices += dv
                if not limit:
                    d_omega[:, i] += dK * 2 * w / self.g
        total = [np.zeros((F, len(self.levels) + 1, m, n, n)) for _ in range(2)]
        split = lambda x: np.concatenate((x.real, x.imag), -1)
        for infinite, classes in rankine.items():
            signs = self._signs(np.inf if infinite else 1.0)
            for c, parts in enumerate(classes):
                if not parts:
                    continue
                left = split(np.concatenate([x[0] for x in parts], -1))
                for out, k in zip(total, (1, 2)):
                    right = np.concatenate([x[k] for x in parts], -1)
                    right = np.concatenate((right.real, -right.imag), -1).T
                    for f in range(F):
                        x = left[:, f] @ right
                        for level, sign in enumerate(signs):
                            out[f, level, c] += sign * x
        vertices += self.mesh.rankine_reverse(self.levels, *total, self.threads)
        # velocity = a / area, a = (N, (c - center) x N)
        Nb += area_bar[..., None] * self.N / self.area[:, None]
        va += vb / self.area[:, None]
        va *= self.body
        Nb -= np.einsum("fnj,nj->fn", vb, velocity)[..., None] * (self.N / self.area[:, None] ** 2)
        Nb += va[:, :, :3] + np.cross(va[:, :, 3:], self.c - self.center)
        cb += np.cross(self.N, va[:, :, 3:])
        return vertices + self.mesh.shapes_reverse(np.stack([cb, Nb], 2)), d_omega

    def _incident_reverse(self, K, heading, c, wave_bar, flux_bar, cb, Nb, d_omega, dK):
        """Add the adjoints for weights (function, n) of the two results of _project."""
        f, q = self._incident(K, heading)
        k = wave_number(K, self.depth) if np.isfinite(self.depth) else K
        _, t, slope, dk_dK = self._profile(K, k)
        d = np.array([np.cos(heading), np.sin(heading)])
        cross = np.zeros_like(t) if np.isinf(self.depth) else 1 - t * t  # derivative of tanh(k (z + h)) by its argument
        for (sx, sy), s, e in zip(self.images, self.sign[c], f):
            e = -self.g * s / self.classes * e
            q_im = np.stack([sx * q[0], sy * q[1], q[2]], -1)  # (n, 3)
            flow = np.sum(self.N * q_im, 1)
            total = (wave_bar + flux_bar * flow) * e
            cb += np.real(total[..., None] * q_im)
            cb[..., 2] += np.real(flux_bar * e * self.N[:, 2] * k * k * cross)
            Nb += np.real((flux_bar * e)[..., None] * q_im)
            along = 1j * (sx * self.c[:, 0] * d[0] + sy * self.c[:, 1] * d[1])
            bend = self.N[:, 2] * k * cross * (self.c[:, 2] + (0.0 if np.isinf(self.depth) else self.depth))
            d_omega += dK * dk_dK * np.real(np.sum(total * (slope + along) + flux_bar * e * (flow / k + bend), -1))
