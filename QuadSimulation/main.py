"""Safety filter off vs on, same scenario (world chosen by SENSING in scenario.py)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import draw_obstacle_trails
from scenario import run_scenario, DIM, START, GOAL, OBSTACLES

configs = {"no safety filter": "none", "CBF-QP": "cbf"}
runs = {label: run_scenario(safety_name=s) for label, s in configs.items()}

print(f"\n{'config':18s} {'reached':>8s} {'collision':>10s} {'min clearance':>14s} {'time':>7s}")
for label, (_, h) in runs.items():
    print(f"{label:18s} {str(h.reached):>8s} {str(h.collided):>10s} {h.clearance.min():>12.2f} m {h.t[-1]:>6.1f}s")

if DIM == 2:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, (model, h) in runs.items():
        ax.plot(*h.x[:, :2].T, label=label)
    draw_obstacle_trails(ax, OBSTACLES, next(iter(runs.values()))[1])      # static obstacles, or start position + track of moving ones
    ax.plot(*START, "go"); ax.plot(*GOAL, "r*", ms=12); ax.set_aspect("equal"); ax.legend()
    ax.set_title("trajectory (obstacles in red; moving ones: start position and dotted track)")
    plt.tight_layout(); plt.savefig("result.png", dpi=110)
