import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from analyticalBilliards import compileScene
from analyticalBilliards import commonTables as T
from analyticalBilliards.utils import plotScene, plotTrajectory

OUT = Path(__file__).parent / "trajectories.png"

# (title, scene, x0, y0, launch angle, speed, events)
PANELS = [
    ("circle, $g = 1$", T.circle(1.0, g=1.0), 0.0, -0.3, 0.35, 1.4, 14),
    ("stadium, $g = 0$", T.stadium(1.0, 1.0), -0.6, 0.2, 0.45, 1.0, 30),
    ("mushroom, $g = 1$", T.mushroom(1.0, 0.5, 1.0, 0.0, g=1.0), -0.5, 0.3,
     0.6, 1.2, 25),
    ("circle with 5 discs, $g = 1$", T.PolyCircle(5, r=0.15, g=1.0), 0.0, -0.75,
     0.9, 1.7, 20),
]

figure, axes = plt.subplots(1, len(PANELS), figsize=(14.0, 3.8),
                            facecolor="white")
for ax, (title, scene, x0, y0, angle, speed, events) in zip(axes, PANELS):
    billiard = compileScene(scene, backend="openmp")
    run = billiard.recordWithIterations(
        [x0], [y0], [speed * np.cos(angle)], [speed * np.sin(angle)],
        iterations=events, save=["x", "y", "vx", "vy"])

    plotScene(scene, ax)
    plotTrajectory(ax, run.x, run.y, run.vx, run.vy, 80, scene.g, [0],
                   (0, events + 1), lw=0.9, alpha=0.9)
    ax.set_title(title, fontsize=11)
    ax.axis("off")

figure.tight_layout()
figure.savefig(OUT, dpi=150, facecolor="white")
print(f"wrote {OUT}")
