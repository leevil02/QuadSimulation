"""Moving obstacles: straight line vs RRT* vs A*, with and without the CBF safety filter.

With SENSING = "noisy" the drone sees the obstacles only through its lidar, in the ideal world it is told their exact
position and velocity. Either way the planners only see a snapshot (no prediction). The CBF allows
moving obstacles an assumed acceleration (OBSTACLE_ACCEL in scenario.py) to cover sudden velocity changes;
"accel 0" shows what happens without that allowance. Each seed gives
random obstacle motion (random walks) and a random starting phase for the patrolling obstacles.
Saves moving_comparison.png.
"""
import copy
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import draw_obstacle_trails
import scenario

assert scenario.DIM == 2, "2D scenes only"
SCENES = [n for n, s in scenario.SCENES.items() if s.moving]
# (planner, safety filter, obstacle_accel allowance (None = scenario default), label)
CONFIGS = [("straight", "cbf", None, "straight + CBF"), ("rrt", "cbf", None, "RRT* + CBF"), ("astar", "cbf", None, "A* + CBF"),
           ("straight", "cbf", 0.0, "straight + CBF, accel 0"), ("astar", "none", None, "A*, no CBF")]
COLORS = {"straight": "tab:orange", "rrt": "tab:blue", "astar": "tab:green"}
SEEDS = range(6)


def scene_with_random_phase(name, seed):
    """A copy of the scene whose obstacles have already been moving for a random time (0-8 s)."""
    rng = np.random.default_rng(1000 + seed)
    obstacles = copy.deepcopy(scenario.SCENES[name].obstacles)
    for _ in range(int(rng.uniform(0, 8) / scenario.DT)):
        for o in obstacles:
            o.step(scenario.DT, rng)
    return obstacles


print(f"{len(SEEDS)} seeds per row; times are simulated seconds\n")
print(f"{'scene':13s} {'configuration':24s} {'reached':>8s} {'collisions':>11s} {'min gap':>8s} {'mean time':>10s} {'replans':>8s}")
for name in SCENES:
    for planner, safety, accel, label in CONFIGS:
        runs = []
        for seed in SEEDS:
            _, h = scenario.run_scenario(scene_name=name, planner_name=planner, safety_name=safety, seed=seed,
                                         obstacles=scene_with_random_phase(name, seed), obstacle_accel=accel)
            runs.append(h)
        t_ok = [h.t[-1] for h in runs if h.reached]
        print(f"{name:13s} {label:24s} {sum(h.reached for h in runs):>6d}/{len(runs)} {sum(h.collided for h in runs):>9d}/{len(runs)} "
              f"{min(h.clearance.min() for h in runs):>7.2f}m {np.mean(t_ok) if t_ok else float('nan'):>9.1f}s "
              f"{np.mean([h.plan_count for h in runs]):>8.0f}")
    print()

fig, axes = plt.subplots(1, len(SCENES), figsize=(5.5 * len(SCENES), 5))
for ax, name in zip(np.atleast_1d(axes), SCENES):
    scene = scenario.SCENES[name]
    draw_obstacle_trails(ax, scene.obstacles, scenario.run_scenario(scene_name=name, planner_name="astar")[1])
    for planner, label in (("straight", "straight + CBF"), ("rrt", "RRT* + CBF"), ("astar", "A* + CBF")):
        _, h = scenario.run_scenario(scene_name=name, planner_name=planner)
        ax.plot(*h.x[:, :2].T, color=COLORS[planner], label=label)
    ax.plot(*scene.start, "go"); ax.plot(*scene.goal, "r*", ms=12)
    (xl, yl), (xh, yh) = scene.bounds
    ax.set_xlim(xl, xh); ax.set_ylim(yl, yh); ax.set_aspect("equal"); ax.set_title(f"{name} (seed 0)")
np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig("moving_comparison.png", dpi=100)
