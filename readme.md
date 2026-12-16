# AnalyticBilliard

AnalyticBilliard (AB) simulates two-dimensional billiards, with gravity along
-y or without it. There is no time step. Between two collisions the particle
follows a parabola (a straight line when `g = 0`) that is evaluated exactly, and
the time of the next collision is found as the root of a polynomial of degree
four or less. Nothing is integrated, so the only error left is floating-point
round-off.

The table is described in Python. AB writes a C++ kernel for it and compiles it
for one of three backends: serial, OpenMP on the CPU, or OpenMP offloaded to an
NVIDIA GPU. The three give the same results bit for bit.

![One trajectory in each of four tables: a circle and a mushroom with gravity, a stadium without it, and a circle with five discs inside, with gravity](docs/trajectories.png)

## Tables

A table is made of three kinds of object:

- walls, which reflect the particle: `Line` (infinite), `LineSegment`,
  `Ellipse` and `EllipseArc`. There is no circle class, a circle is an ellipse
  with equal radii;
- portals: a particle that hits the `entry` segment comes out of the `exit`
  segment. They work in one direction, so a two-way passage is two portals.
  Periodic tables, such as the Lorentz gas, are built with them;
- basins, which end the run of a particle that reaches them. They are used for
  escape problems and can be any of the wall shapes.

![The circle, oval, stadium, lemon and mushroom tables from commonTables](docs/commonTables.png)

After a table is compiled, its numbers can be changed without compiling again:
the shape parameters, the basin positions and labels, the portal flips, `g` and
`deadTime`. A new build is needed only when an object is added, removed or
changes type. Builds are kept in `.abcache/`, and a table with the same objects
as a previous one reuses its build.

## Requirements

- Linux, Python 3.10 or newer, `numpy` and `matplotlib`.
- `g++`, with OpenMP for the `openmp` backend.
- For the `gpu_openmp` backend, an NVIDIA GPU and the NVIDIA HPC SDK (`nvc++`).
  AB looks for `nvc++` in `/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/compilers/bin/`;
  if yours is elsewhere, set `AB_NVCXX` to it. The GPU
  architecture is `cc89` by default; set `AB_GPUARCH` to change it, or to
  `ccnative` to build for the GPU in the machine.

`containers/` has two Apptainer definitions with the compilers and Python
packages installed: `openmp.def` for the CPU backends and `gpu.def` for all
three.

## Install

    git clone https://github.com/Farinha96br/AnalyticBilliard.git
    cd AnalyticBilliard
    pip install -e .

The install must be editable (`-e`), because the C++ in `src/cpp/` is compiled
at run time from its place in the source tree.

## Usage

A circle of radius 1 with `g = 1` and 1000 particles released from rest:

```python
import numpy as np
from analyticBilliards import Ellipse, Scene, compileScene

scene = Scene(g=1.0, solidObjects=[Ellipse(0.0, 0.0, 1.0, 1.0, 0.0)])
billiard = compileScene(scene, backend="openmp")

n = 1000
x = np.full(n, 0.2)
y = np.linspace(-0.5, 0.5, n)
run = billiard.recordWithIterations(x, y, np.zeros(n), np.zeros(n),
                                    iterations=10_000)

run.x.shape   # (1000, 10001): one row per particle, one column per event
```

A run can be recorded in two ways:

- `recordWithIterations(..., iterations=N)` stores the initial state and then
  the state after each of the next `N` events (bounces, portal crossings,
  absorptions);
- `recordWithTime(..., tf=T, dt=D)` stores the state at `t = 0, D, 2D, ...`
  up to `T`. `D` is not a step size, the trajectory is evaluated exactly at
  those times.

The `save=` argument chooses the columns, out of `t`, `x`, `y`, `vx`, `vy`,
`Energy` and, for `recordWithIterations` only, `evType`. Only the chosen
columns are allocated.

For escape problems, `getBasins` stores only where each particle ended, one row
per particle, however long the run:

```python
from analyticBilliards import LineSegment, updateScene

scene = Scene(g=1.0, solidObjects=[Ellipse(0.0, 0.0, 1.0, 1.0, 0.0)],
              basinObjects={1: [LineSegment(-0.999, -0.05, -0.999, 0.05)],
                            2: [LineSegment(0.999, -0.05, 0.999, 0.05)]})
billiard = compileScene(scene, backend="openmp")

x, y = np.meshgrid(np.linspace(-0.7, 0.7, 200), np.linspace(-0.7, 0.7, 200))
esc = billiard.getBasins(x.ravel(), y.ravel(), np.ones(x.size),
                         np.zeros(x.size), tf=1000.0)
esc.id        # the basin that took each particle, 0 if none did by t = 1000

scene.g = 0.5
updateScene(scene, billiard)   # g changes, nothing is recompiled
```

The notebook [gettingStarted.ipynb](gettingStarted.ipynb) covers the same
ground in more detail.

## Ready-made tables and plotting

`analyticBilliards.commonTables` builds common tables:

```python
from analyticBilliards import commonTables as T

T.stadium(r=1.0, a=1.0)
T.mushroom(R=1.0, w=0.5, h=1.0, offset=0.2, g=1.0)
T.lorentzGas(w=0.1)
```

The classic tables are `circle`, `oval`, `stadium`, `lemon`, `mushroom`,
`poliLine`, `poliLineSeg`, `flower` and `PolyCircle`. The ones used in the
benchmarks are `rectangle`, `nestedEllipses`, `nestedEllipseArcs`,
`stackedLineSegs`, `stackedLines`, `portalBox` and `lorentzGas`.

`analyticBilliards.utils` has `plotScene` and `plotTrajectory` to draw a table
and its trajectories with matplotlib, and `toBirkoff` to get the Birkhoff
coordinates of the collisions. [utilsExample.py](utilsExample.py) uses all
three.

## Examples and benchmarks

`paper_examples/` has the examples from the paper:

- `example1.py`: trajectories in a circle under gravity;
- `escapeBasins.py`: escape basins of a circle with two exits, for about
  3.3 million initial conditions, on the GPU;
- `klagesDellago.py`: the diffusion coefficient of the periodic Lorentz gas
  against the gap between discs, compared with R. Klages and C. Dellago,
  J. Stat. Phys. 101, 145 (2000). It takes about 20 minutes, and
  `klagesDellagoPlot.py` makes the figure.

<img src="docs/escapeBasins.png" alt="Escape basins of a circle under gravity with two exits" width="400">

`benchmarks/` measures compile time, throughput, scaling with threads and
particles, I/O cost and energy drift. See
[benchmarks/README.md](benchmarks/README.md).

## Logging

AB is silent by default. Set `AB_LOG` to a logging level to see builds, cache
hits, memory estimates and particles that stopped early:

    AB_LOG=INFO python myScript.py

## Tests

Run `pytest tests/` from the repo root. It needs `numpy`, `pytest` and `g++`.
The suite compiles its own scenes, so the first run spends a second or two
building and later runs load from `.abcache/`. It uses the `linear` backend by
default; pass `--backend openmp`, or `--backend gpu_openmp` on a machine with a
GPU, to run the same checks on another backend.

On `gpu_openmp` the whole suite passes and the results are bit for bit the ones
the CPU backends give, but the process still **exits with code 1**. The suite
loads one shared library per scene shape, and NVIDIA's OpenMP runtime
mishandles shutdown when more than one offload library is loaded: the first
frees its device memory and destroys the CUDA context, and the rest then fail
to free theirs, which prints

    Accelerator Fatal Error: call to cuMemFree returned error 709
    (CUDA_ERROR_CONTEXT_IS_DESTROYED)

This happens after every test has run, so no result is affected. Read the
pytest report and ignore the exit code, or run each test in its own process
(`pytest --forked`, which needs pytest-forked) if something depends on that
code.

## License

AB is distributed under the GNU General Public License, version 3 or (at your
option) any later version. The full text is in [LICENSE](LICENSE).
