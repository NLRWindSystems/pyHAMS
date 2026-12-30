"""Files of HAMS and WAMIT."""
import numpy as np

from .depth import wave_number


def read_mesh(path):
    """Read a mesh in the format of HAMS (.pnl): panels (n, 4, 3), and whether x = 0 and y = 0 are planes of symmetry."""
    with open(path) as f:
        rows = [line.split() for line in f]

    def after(word):
        return next(i for i, r in enumerate(rows) if r[:1] == ["#Start"] and word in r) + 1

    sizes = next(i for i, r in enumerate(rows) if len(r) == 4 and all(x.lstrip("-").isdigit() for x in r))
    n_panels, n_nodes, xsym, ysym = (int(x) for x in rows[sizes])
    if n_panels == 0:
        return np.zeros((0, 4, 3)), bool(xsym), bool(ysym)
    i, j = after("Coordinates"), after("Relations")
    nodes = {int(r[0]): [float(x.replace("D", "E")) for x in r[1:4]] for r in rows[i : i + n_nodes]}
    panels = []
    for r in rows[j : j + n_panels]:
        ids = [int(x) for x in r[2 : 2 + int(r[1])]]
        panels.append([nodes[k] for k in (ids + ids[-1:])[:4]])
    return np.array(panels), bool(xsym), bool(ysym)


def write_mesh(path, vertices, xsym=False, ysym=False):
    """Write panels (n, 4, 3) in the format of HAMS (.pnl)."""
    vertices = np.asarray(vertices, float)
    nodes, ids = np.unique(vertices.reshape(-1, 3), axis=0, return_inverse=True)
    with open(path, "w") as f:
        f.write("    --------------Hull Mesh File---------------\n\n    # Number of Panels, Nodes, X-Symmetry and Y-Symmetry\n")
        f.write("{:12d}{:12d}{:12d}{:12d}\n\n".format(len(vertices), len(nodes), int(xsym), int(ysym)))
        f.write("    #Start Definition of Node Coordinates     ! node_number   x   y   z\n")
        for i, x in enumerate(nodes):
            f.write("{:8d}{:18.8f}{:18.8f}{:18.8f}\n".format(i + 1, *x))
        f.write("   #End Definition of Node Coordinates\n\n")
        f.write("   #Start Definition of Node Relations   ! panel_number number_of_vertices   Vertex1_ID   Vertex2_ID   Vertex3_ID   (Vertex4_ID)\n")
        for i, p in enumerate(ids.reshape(-1, 4)):
            unique = list(dict.fromkeys(p + 1))
            f.write("{:8d}{:5d}".format(i + 1, len(unique)) + "".join("{:10d}".format(k) for k in unique) + "\n")
        f.write("   #End Definition of Node Relations\n\n    --------------End Hull Mesh File---------------\n")


def read_control(path):
    """Read the control file of HAMS.  Returns a dict with depth, limits, omega (rad/s), output (type), headings (deg), center,
    length, lid (whether to remove irregular frequencies) and threads.  A negative depth means deep water, as in HAMS."""
    with open(path) as f:
        rows = [r for r in (line.split() for line in f) if r]
    number = lambda x: float(x.upper().replace("D", "E"))
    at = {r[0]: i for i, r in enumerate(rows)}
    last = lambda key: rows[at[key]][-1]

    def series(count, first, step):
        n = int(last(count))
        if n < 0:
            return number(last(first)) + np.arange(-n) * number(last(step))
        values, i = [], at[count] + 1
        while len(values) < n:
            values += [number(x) for x in rows[i]]
            i += 1
        return np.array(values[:n])

    depth = number(last("Waterdepth"))
    return dict(
        depth=np.inf if depth <= 0 else depth,
        limits=bool(int(last("0_inf_frequency_limits"))),
        input=int(last("Input_frequency_type")),
        output=int(last("Output_frequency_type")),
        frequencies=series("Number_of_frequencies", "Minimum_frequency_Wmin", "Frequency_step"),
        headings=series("Number_of_headings", "Minimum_heading", "Heading_step"),
        center=np.array([number(x) for x in rows[at["Reference_body_center"]][1:4]]),
        length=number(last("Reference_body_length")),
        lid=bool(int(last("If_remove_irr_freq"))),
        threads=int(rows[at["Number"]][-1]) if "Number" in at else None,
    )


def to_omega(x, kind, depth, g):
    """Angular frequency from 1: wave number in deep water, 2: wave number, 3: angular frequency, 4: period, 5: wavelength."""
    x = np.asarray(x, float)
    if kind == 1:
        return np.sqrt(g * x)
    if kind in (2, 5):
        k = x if kind == 2 else 2 * np.pi / x
        return np.sqrt(g * k * np.tanh(k * depth))
    if kind in (3, 4):
        return x if kind == 3 else 2 * np.pi / x
    raise ValueError("unknown type of frequency: {}".format(kind))


def from_omega(w, kind, depth, g):
    """The inverse of `to_omega`, for positive finite w."""
    w = np.asarray(w, float)
    K = w**2 / g
    if kind == 1:
        return K
    if kind in (2, 5):
        k = K if np.isinf(depth) else np.array([wave_number(x, depth) for x in np.atleast_1d(K)]).reshape(K.shape)
        return k if kind == 2 else 2 * np.pi / k
    if kind in (3, 4):
        return w if kind == 3 else 2 * np.pi / w
    raise ValueError("unknown type of frequency: {}".format(kind))


def write_wamit(path, solution, output=4, length=1.0):
    """Write path.1 (added mass and damping) and path.3 (excitation) with the scaling of WAMIT.

    The zero and infinite frequencies, if solved for, are marked by -1 and 0 for periods and wavelengths, and by 0 and -1 for the
    other types.  Lowest frequencies come first.  As in WAMIT the excitation is for motion exp(+i w t), the conjugate of the solution.
    """
    s, L = solution.solver, length
    w = solution.omega
    limit = (w == 0) | np.isinf(w)
    label = np.zeros(len(w))
    label[~limit] = from_omega(w[~limit], output, s.depth, s.g)
    inverse = output in (4, 5)
    label[w == 0], label[np.isinf(w)] = (-1.0, 0.0) if inverse else (0.0, -1.0)
    turn = np.array([0, 0, 0, 1, 1, 1])
    with open(path + ".1", "w") as f:
        for i in sorted(range(len(w)), key=lambda i: (not limit[i], w[i])):
            for a in range(6):
                for b in range(6):
                    scale = s.rho * L ** (3 + turn[a] + turn[b])
                    f.write("{:14.6E}{:6d}{:6d}{:14.6E}".format(label[i], a + 1, b + 1, solution.added_mass[i, a, b] / scale))
                    f.write("\n" if limit[i] else "{:14.6E}\n".format(solution.damping[i, a, b] / (scale * w[i])))
    with open(path + ".3", "w") as f:
        for i in np.flatnonzero(~limit)[np.argsort(w[~limit])]:
            for h, heading in enumerate(np.rad2deg(solution.headings)):
                for a in range(6):
                    x = np.conj(solution.excitation[i, h, a]) / (s.rho * s.g * L ** (2 + turn[a]))
                    row = (label[i], heading, a + 1, abs(x), np.angle(x, deg=True), x.real, x.imag)
                    f.write("{:14.6E}{:14.6E}{:6d}{:14.6E}{:14.6E}{:14.6E}{:14.6E}\n".format(*row))
