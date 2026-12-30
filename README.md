# pyHAMS

Radiation and diffraction of water waves by floating and fixed bodies with the panel method, for use by
[RAFT](https://github.com/NLRWindSystems/RAFT), [WEIS](https://github.com/WISDEM/WEIS) and
[RAWT](https://github.com/gbarter/RAWT).

Version 2 is a new implementation in C++ and Python. Version 1 wrapped the Fortran code
[HAMS](https://github.com/YingyiLiu/HAMS). New in version 2:

- exact derivatives of added mass, damping and excitation with respect to the mesh and the frequency
- no Fortran compiler and no LAPACK library needed; it installs from source with any C++17 compiler
- planes of symmetry that reduce the size of the problem
- the water depth is respected (see below)

## Use

```python
import numpy as np
from pyhams import Solver

# panels: (n, 4, 3), corners counterclockwise seen from the water; here one quarter of the body
solver = Solver(panels, xsym=True, ysym=True, depth=200.0)
result = solver.solve(omega=np.linspace(0.1, 2.0, 20), headings=[0.0])
result.added_mass, result.damping   # (20, 6, 6)
result.excitation                   # (20, 1, 6), complex, for motion exp(-i w t)

# derivatives of any function of the results, here of the added mass in surge at the first frequency
weights = np.zeros((20, 6, 6)); weights[0, 0, 0] = 1
d_panels, d_omega = result.reverse(added_mass=weights)
```

`Member` and `Body` make the panels of straight circular and rectangular members, and carry the derivatives on to the design:

```python
from pyhams import Body, Member

column = Member(ends=[[0, 0, -20], [0, 0, 15]], size=[10.0, 10.0], panel=2.0)       # diameters
pontoon = Member(ends=[[5, 0, -16.5], [45.5, 0, -16.5]], size=[[7.0, 12.5]] * 2)    # height and width
body = Body([column, pontoon])
result = Solver(body.vertices, depth=200.0).solve(omega)
d_panels, _ = result.reverse(added_mass=weights)
for d_ends, d_size in body.reverse(d_panels):
    ...
```

The waves that leave the body give the mean drift force in regular waves, the largest part of the slow forces of second order:

```python
far = 2 * np.pi * np.arange(32) / 32          # directions, evenly over the circle
result = solver.solve(omega, headings=[0.0], far=far)
result.drift(motions)                         # (20, 1, 2) N in x and y for 1 m amplitude; motions: (20, 1, 6), or None for a fixed body
result.scattering, result.radiation           # the waves themselves; `reverse` also takes weights of these
```

For the VolturnUS-S the drift in surge is within 6% of that of WAMIT for waves between 5 and 7 s.

Members are closed at both ends and meshed one by one. `Body(members, union=True)` removes what lies inside of other members and cuts the panels
exactly along the joints, also with derivatives. Let the ends of a member reach into the ones it joins: an end that only touches a column leaves a gap,
which for the VolturnUS-S changes the heave force by up to a factor of two.

Panels of a lid on the water plane inside the body, marked with `lid`, remove the irregular frequencies.

The functions of version 1 that work with the files of HAMS are still in `pyhams.pyhams` (`create_hams_dirs`,
`write_control_file`, `write_hydrostatic_file`, `run_hams`, `read_wamit1`, `read_wamit3`), so RAFT works without changes.
Only the files in WAMIT format are written, without pressures and motions (`.4`, `.6p`).

## Water depth in version 1

`write_control_file` of version 1 wrote the depth as a negative number, which HAMS takes for infinitely deep water. All
its results are therefore for deep water, whatever `waterDepth` was given. The difference is large when the depth is less than
about a third of the wavelength. For the cylinder in `test/`, with a radius of 1 m in 10 m of water, the force in surge at
0.5 rad/s was half of the correct one.

## Conventions

| | pyHAMS 2 | Capytaine | WAMIT, and files `.1`, `.3` |
|---|---|---|---|
| time | exp(-i w t) | same | exp(+i w t): excitation is the conjugate |
| wave of unit amplitude | -i g/w exp(k z + i k x), crest at the origin at t = 0 | same | minus the conjugate |
| normal | into the water | same | into the body |
| Green function | 1/r + ... | -1/(4 pi) (1/r + ...) | 1/r + ... |
| radiation potential | for unit velocity | for unit motion, -i w times it | |
| angles | radians | radians | degrees |

The tests compare added mass, damping and the complex excitation with Capytaine 3.1 on the same panels (differences below 1%) and with the WAMIT results of
the IEA 15 MW reference turbine on the VolturnUS-S. With panels of 3 m added mass is within 4% of WAMIT, with 2 m within 2%, and the forces in surge, heave and pitch mostly within 1% and 1 degree.

## Theory

Constant potential on each panel, direct (Green's third identity) formulation. Integrals of 1/r and its derivative are
exact on nearby panels. The free-surface part of the Green function is interpolated from tables that are computed at
first use, for deep water in the two variables on which it depends (`pyhams/tables.py`), for finite depth at each frequency
(`pyhams/depth.py`). Excitation follows from the Haskind relation. The lid is that of Lee, Newman and Zhu (1996).

## Install and test

    pip install .
    pip install pytest && pytest

## License

Apache License 2.0
