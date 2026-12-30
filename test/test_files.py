import os
import shutil

import numpy as np
import pytest
from meshes import hemisphere

import pyhams.pyhams as ph
from pyhams import files

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Cylinder")


@pytest.mark.parametrize("depth, reference", [(np.inf, "truth"), (10.0, "truth_10m")])
def test_cylinder_against_hams(tmp_path, depth, reference):
    """The Fortran version, on the same mesh.  "truth" was made for a depth of -10 m, which HAMS takes for deep water."""
    path = str(tmp_path)
    shutil.copytree(os.path.join(HERE, "Input"), os.path.join(path, "Input"))
    ph.create_hams_dirs(path)
    ph.write_hydrostatic_file(path, kHydro=np.diag([0, 0, 1025 * 9.80665 * np.pi, 5.0, 6.0, 0]))
    truth1 = np.loadtxt(os.path.join(HERE, reference, "Buoy.1"))
    truth3 = np.loadtxt(os.path.join(HERE, reference, "Buoy.3"))
    label = np.unique(truth1[:, 0])
    kind = 4 if np.isinf(depth) else 3
    ph.write_control_file(path, waterDepth=depth, iFType=kind, oFType=4, numFreqs=len(label), freqList=label, numHeadings=2, headingList=[0.0, 90.0], irr=1)
    ph.run_hams(path)
    out = os.path.join(path, "Output", "Wamit_format", "Buoy")
    A, B, w = ph.read_wamit1(out + ".1", TFlag=True)
    _, _, re, im, w3, headings = ph.read_wamit3(out + ".3", TFlag=True)
    assert list(w[:2]) == [-1.0, 0.0]  # the marks for zero and infinite frequency
    assert list(headings) == [0.0, 90.0]
    omega = files.to_omega(label, kind, depth, 9.80665)
    for i, x in enumerate(omega):
        k, k3 = np.argmin(abs(w - x)), np.argmin(abs(w3 - x))
        t1 = truth1[truth1[:, 0] == label[i]]
        t3 = truth3[(truth3[:, 0] == label[i]) & (truth3[:, 1] == 0)]
        a, b = (t1[:, c].reshape(6, 6) for c in (3, 4))
        for j in (0, 1, 2):
            assert abs(A[j, j, k] - a[j, j]) < 0.03 * abs(a[j, j]) + 0.01
            assert abs(B[j, j, k] - b[j, j]) < 0.03
        assert abs(A[0, 4, k] - a[0, 4]) < 0.01
        X = re[0, :, k3] + 1j * im[0, :, k3]
        # the older files were written for exp(-i w t)
        assert np.all(abs(X - (t3[:, 5] + (-1j if np.isinf(depth) else 1j) * t3[:, 6])) < 0.08)
    K = np.loadtxt(out + ".hst")
    assert abs(K[14, 2] - np.pi) < 1e-5


def test_mesh_file(tmp_path):
    v = hemisphere(3, 4)
    path = os.path.join(str(tmp_path), "a.pnl")
    files.write_mesh(path, v, True, True)
    w, x, y = files.read_mesh(path)
    assert (x, y) == (True, True)
    assert len(w) == len(v)
    for a, b in zip(w, v):  # a triangle may repeat another corner
        np.testing.assert_allclose(np.unique(a.round(7), axis=0), np.unique(b.round(7), axis=0), atol=1e-6)


def test_frequencies():
    w = np.array([0.3, 1.2])
    for h in (np.inf, 20.0):
        for kind in range(1, 6):
            np.testing.assert_allclose(files.to_omega(files.from_omega(w, kind, h, 9.8), kind, h, 9.8), w, rtol=1e-12)
