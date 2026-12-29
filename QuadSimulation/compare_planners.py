"""Straight line + CBF  vs  RRT* + CBF  vs  A* + CBF, on every scene in scenario.py.
Same controller, same safety filter; only the planner changes. Saves planner_comparison.png."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import obstacle_patch, draw_search
import scenario

assert scenario.DIM == 2, "2D scenes only"
PLANNERS = {"straight": "straight line + CBF", "rrt": "RRT* + CBF", "astar": "A* + CBF"}
COLORS = {"straight": "tab:orange", "rrt": "tab:blue", "astar": "tab:green"}


def grid_shortest_length(scene, inflate, h=0.03):
    """Reference value: shortest path for the drone CENTRE avoiding obstacles inflated by `inflate`,
    by Dijkstra on a fine grid with 16 neighbours. It is an UPPER bound on the true optimum
    (within about 1%)."""
    (x0, y0), (x1, y1) = scene.bounds
    xs, ys = np.arange(x0, x1, h), np.arange(y0, y1, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nx, ny = X.shape
    free = np.ones(X.shape, bool)
    grid = np.stack([X, Y], axis=-1)
    for o in scene.obstacles:
        free &= o.signed_distance(grid) > inflate
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, w = [], [], []
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]:
        if dy >= 0:
            a, b, ok = idx[:nx - dx, :ny - dy], idx[dx:, dy:], free[:nx - dx, :ny - dy] & free[dx:, dy:]
        else:
            a, b, ok = idx[:nx - dx, -dy:], idx[dx:, :ny + dy], free[:nx - dx, -dy:] & free[dx:, :ny + dy]
        rows.append(a[ok]); cols.append(b[ok]); w.append(np.full(ok.sum(), h * np.hypot(dx, dy)))
    G = sp.coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny,) * 2)
    cell = lambda p: idx[int(round((p[0] - x0) / h)), int(round((p[1] - y0) / h))]
    return dijkstra(G, directed=False, indices=cell(scene.start))[cell(scene.goal)]


STATIC = {name: scene for name, scene in scenario.SCENES.items() if not scene.moving}   # moving scenes: compare_moving.py
results = {}
print(f"{'scene':14s} {'planner':20s} {'reached':>8s} {'time':>7s} {'path':>7s} {'shortest*':>10s} {'plan':>6s} {'min gap':>8s} {'peak v':>7s} {'CBF on':>7s}")
for name, scene in STATIC.items():
    shortest = grid_shortest_length(scene, scenario.DRONE_RADIUS + scenario.PLAN_MARGIN)
    for key, label in PLANNERS.items():
        _, h = scenario.run_scenario(planner_name=key, scene_name=name)
        results[(name, key)] = h
        pos = np.vstack([scene.start, h.x[:, :2]])
        length = np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))
        active = np.mean(np.linalg.norm(h.a_safe - h.a_nom, axis=1) > 1e-3) * 100
        plan_t = f"{h.plan_info['plan_time']:5.2f}s" if h.plan_info else "     -"
        print(f"{name:14s} {label:20s} {str(h.reached):>8s} {h.t[-1]:6.1f}s {length:6.1f}m {shortest:9.1f}m {plan_t} "
              f"{h.clearance.min():7.2f}m {np.linalg.norm(h.x[:, 2:], axis=1).max():5.2f}m/s {active:6.0f}%")
print("* shortest path for the drone centre with the planner's clearance (grid estimate, ~1% upper bound)")

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, scene) in zip(axes.ravel(), STATIC.items()):
    for o in scene.obstacles:
        ax.add_patch(obstacle_patch(o, color="tab:red", alpha=0.4))
    for key, label in (("rrt", "RRT*"), ("astar", "A*")):          # what each planner explored, and its path
        draw_search(ax, results[(name, key)].plan_info,
                    path_kw=dict(color=COLORS[key], ls="--", lw=1, label=f"{label} planned path"))
    for key, label in PLANNERS.items():
        ax.plot(*results[(name, key)].x[:, :2].T, color=COLORS[key], label=f"{label} (flown)")
    ax.plot(*scene.start, "go"); ax.plot(*scene.goal, "r*", ms=12)
    (xl, yl), (xh, yh) = scene.bounds
    ax.set_xlim(xl, xh); ax.set_ylim(yl, yh); ax.set_aspect("equal"); ax.set_title(name)
axes[0, 0].legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig("planner_comparison.png", dpi=100)
