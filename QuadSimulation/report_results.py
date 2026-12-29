"""Every figure and every number of the report (../report/main.tex), from ideal to realistic. Takes a few minutes.

    python report_results.py            all of it (3D parts run in a second process with DRONE_DIM=3)

Writes ../report/figures/*.pdf and ../report/results.txt.
"""
import contextlib
import copy
import io
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scenario
from compare_sensing import attitude_errors

OUT = Path(__file__).resolve().parent.parent / "report"
FIG = OUT / "figures"
D = scenario.DIM
STAGES = [("double_integrator", "ideal"), ("quadrotor", "ideal"), ("quadrotor", "noisy")]
STATIC_SEEDS, MOVING_SEEDS, STRESS_SEEDS = 10, 30, 200
WORKERS = max(1, (os.cpu_count() or 2) * 3 // 4)

# colours: obstacles red as in the rest of the project; series in a fixed colour-blind safe order
BLUE, ORANGE, AQUA, RED, INK, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#191919", "#666666"


# ------------------------------------------------------------------------------------------
# Flights
# ------------------------------------------------------------------------------------------
def moved(name, seed):
    """The scene's obstacles after moving for a random time (0-8 s), so that every seed is a different situation."""
    rng = np.random.default_rng(1000 + seed)
    obstacles = copy.deepcopy(scenario.SCENES[name].obstacles)
    for _ in range(int(rng.uniform(0, 8) / scenario.DT)):
        for o in obstacles:
            o.step(scenario.DT, rng)
    return obstacles


def quiet(**kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return scenario.run_scenario(**kwargs)[1]


def fly(job):
    """job = dict of run_scenario arguments (+ "vary": random starting phase). Returns the summary of one flight."""
    kw = dict(job)
    if kw.pop("vary", False):
        kw["obstacles"] = moved(kw["scene_name"], kw["seed"])
    h = quiet(max_time=30, **kw)
    pos = np.vstack([scenario.SCENES[kw["scene_name"]].start, h.x[:, :D]])
    out = dict(ok=h.reached, hit=h.collided, t=h.t[-1], gap=h.clearance.min(), goal=h.final_error,
               length=np.linalg.norm(np.diff(pos, axis=0), axis=1).sum(), vmax=np.linalg.norm(h.x[:, D:], axis=1).max(),
               plan=(h.plan_info or {}).get("plan_time", np.nan), active=np.mean(np.linalg.norm(h.a_safe - h.a_nom, axis=1) > 1e-3))
    if h.nav[0] is not None:
        e = np.column_stack([h.x - h.x_hat, attitude_errors(h)])
        n = e.shape[1]
        out.update(ep=np.mean(e[:, :D]**2) * D, ev=np.mean(e[:, D:2 * D]**2) * D, ea=np.mean(np.sum(e[:, 2 * D:]**2, axis=1)),
                   nees=np.mean([q @ np.linalg.solve(r["P"][:n, :n], q) for q, r in zip(e, h.nav)]), n=n)
    return out


def summary(r):
    ok = [x for x in r if x["ok"]]
    return (f"reached {len(ok):2d}/{len(r)}  collided {sum(bool(x['hit']) for x in r):2d}/{len(r)}  min gap {min(x['gap'] for x in r):5.2f}  "
            f"time {np.mean([x['t'] for x in ok]) if ok else np.nan:5.1f}  goal error {np.mean([x['goal'] for x in ok]) if ok else np.nan:4.2f}")


def tables(pool):
    scenes = scenario.SCENES
    groups = {}

    def add(title, label, seeds, **kw):
        groups.setdefault(title, {})[label] = [dict(kw, seed=s) for s in range(seeds)]

    ideal = dict(model_name="double_integrator", sensing="ideal")
    if D == 2:
        for name in (n for n, s in scenes.items() if not s.moving):
            for planner in ("straight", "rrt", "astar"):
                add("PLANNERS (static, double integrator, ideal)", f"{name:14s} {planner:9s}", 1, scene_name=name, planner_name=planner, **ideal)
        for name in (n for n, s in scenes.items() if s.moving):
            for planner, safety, accel in (("astar", "none", None), ("astar", "cbf", 0.0), ("astar", "cbf", None), ("straight", "cbf", None)):
                add("AVOIDANCE (moving, double integrator, ideal)", f"{name:14s} {planner:9s} {safety:5s} allowance {'3' if accel is None else '0'}",
                    MOVING_SEEDS, scene_name=name, planner_name=planner, safety_name=safety, obstacle_accel=accel, vary=True, **ideal)
    for name, s in scenes.items():
        for model, sensing in STAGES:
            add(f"STAGES ({D}D, A*)", f"{name:14s} {model:18s} {sensing:6s}", MOVING_SEEDS if s.moving else STATIC_SEEDS,
                scene_name=name, planner_name="astar", model_name=model, sensing=sensing, vary=s.moving)
    if D == 2:                                            # rare events need many flights: the most crowded scene
        for model, sensing in STAGES:
            add("STRESS (2D, A*)", f"{'random_balls':14s} {model:18s} {sensing:6s}", STRESS_SEEDS, scene_name="random_balls",
                planner_name="astar", model_name=model, sensing=sensing, vary=True)
    jobs = [j for g in groups.values() for js in g.values() for j in js]
    results = iter(pool.map(fly, jobs, chunksize=2))
    lines, noisy = [], []
    for title, rows in groups.items():
        lines.append(f"\n{title}")
        for label, js in rows.items():
            r = [next(results) for _ in js]
            line = f"  {label:42s} {summary(r)}"
            if title.startswith("PLANNERS"):
                x = r[0]
                line += f"  length {x['length']:5.1f}  plan {x['plan']:5.2f}s  vmax {x['vmax']:4.2f}  CBF active {100 * x['active']:3.0f}%"
            lines.append(line)
            if "ep" in r[0] and not title.startswith("STRESS"):
                noisy += r
    rms = lambda k: np.sqrt(np.mean([x[k] for x in noisy]))
    lines += [f"\nEKF ({D}D, quadrotor, {len(noisy)} flights)",
              f"  RMS position {rms('ep'):.3f} m  velocity {rms('ev'):.3f} m/s  attitude {np.degrees(rms('ea')):.2f} deg  "
              f"NEES {np.mean([x['nees'] for x in noisy]):.2f} (expected {noisy[0]['n']})"]
    return lines


def controller_table():
    """No obstacles: from A to B with each controller, for both models."""
    lines, flights = ["\nCONTROLLERS (no obstacles, straight-line planner, until within 0.1 m and slower than 0.2 m/s)"], {}
    for model in ("double_integrator", "quadrotor"):
        for c in ("pid", "lqr", "mpc"):
            h = quiet(controller_name=c, planner_name="straight", scene_name="two_balls", obstacles=[], model_name=model,
                      sensing="ideal", safety_name="none", goal_speed_tol=0.2)
            flights[model, c] = h
            over = max(0.0, (h.x[:, :2] @ scenario.SCENES["two_balls"].goal).max() / np.linalg.norm(scenario.SCENES["two_balls"].goal)
                       - np.linalg.norm(scenario.SCENES["two_balls"].goal))
            lines.append(f"  {model:18s} {c}  settled {h.reached}  time {h.t[-1]:5.2f}  peak speed {np.linalg.norm(h.x[:, 2:], axis=1).max():4.2f}  "
                         f"effort {np.sum(h.a_safe**2) * scenario.DT:5.1f}  overshoot {over:4.2f}")
    return lines, flights


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.edgecolor": "#b0b0b0", "axes.labelcolor": GREY, "text.color": INK,
                         "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight"})
    return plt


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")


def scene_axes(ax, scene, up="z"):
    (xl, yl), (xh, yh) = scene.bounds
    ax.set_xlim(xl, xh); ax.set_ylim(yl, yh); ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x [m]"); ax.set_ylabel(f"{up} [m]")
    ax.plot(*scene.start, "o", color="#008a17", ms=6, zorder=6); ax.plot(*scene.goal, "*", color=RED, ms=12, zorder=6)


def draw_quadrotor(ax, p, R, r=0.3, color=INK):
    """Side view: the body as a bar with a rotor at each end, at the true tilt."""
    from matplotlib.patches import Circle
    ax.add_patch(Circle(p, r, color=color, alpha=0.12, lw=0, zorder=4))
    arm = R @ np.array([r, 0.0])
    ax.plot([p[0] - arm[0], p[0] + arm[0]], [p[1] - arm[1], p[1] + arm[1]], color=color, lw=1.6, zorder=5)
    for side in (-1, 1):
        hub = p + side * arm + R @ np.array([0, 0.07])
        blade = R @ np.array([0.13, 0.0])
        ax.plot([hub[0] - blade[0], hub[0] + blade[0]], [hub[1] - blade[1], hub[1] + blade[1]], color=color, lw=1.2, zorder=5)


def figures_2d(flights):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from plotting import draw_search, obstacle_patch
    from vehicle import GRAVITY, QuadrotorVehicle
    from navigation import PerfectNavigation
    plt = style()
    names = {"pid": ("PID", BLUE), "lqr": ("LQR", ORANGE), "mpc": ("MPC", AQUA)}
    scenes = scenario.SCENES
    ideal = dict(model_name="double_integrator", sensing="ideal")

    # 1. A to B without obstacles
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    goal = scenes["two_balls"].goal
    for c, (label, color) in names.items():
        h = flights["double_integrator", c]
        axes[0].plot(h.t, np.linalg.norm(h.x[:, :2] - goal, axis=1), color=color, label=label)
        axes[1].plot(h.t, np.linalg.norm(h.x[:, 2:], axis=1), color=color, label=label)
    axes[0].set_ylabel("distance to goal [m]"); axes[1].set_ylabel("speed [m/s]")
    axes[1].axhline(scenario.V_MAX, color=GREY, lw=1, ls="--")
    axes[1].text(axes[1].get_xlim()[1], scenario.V_MAX + 0.06, "planner's speed limit", ha="right", color=GREY, fontsize=8)
    for ax in axes: ax.set_xlabel("time [s]"); ax.set_ylim(bottom=0)
    axes[0].legend(); fig.tight_layout(); save(fig, "free_flight")

    # 2. planners
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, (planner, title) in zip(axes, (("straight", "straight line + CBF"), ("rrt", "RRT* + CBF"), ("astar", "A* + CBF"))):
        h = quiet(scene_name="cup", planner_name=planner, max_time=20, **ideal)
        scene_axes(ax, scenes["cup"])
        draw_search(ax, h.plan_info, path_kw=dict(color=INK, ls="--", lw=1))
        for o in scenes["cup"].obstacles: ax.add_patch(obstacle_patch(o, color=RED, alpha=0.35, lw=0))
        ax.plot(*h.x[:, :2].T, color=BLUE); ax.set_title(title)
    for ax in axes[1:]: ax.set_ylabel("")
    fig.legend(handles=[Line2D([], [], color=BLUE, label="flown path"), Line2D([], [], color=INK, ls="--", lw=1, label="planned path"),
                        Line2D([], [], color="0.75", lw=1, label="explored by the planner"), Patch(color=RED, alpha=0.35, lw=0, label="obstacle")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(); save(fig, "planners")

    # 3. moving obstacles, ideal: three moments of one flight
    h = quiet(scene_name="mixed", planner_name="astar", seed=0, **ideal)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, share in zip(axes, (0.2, 0.55, 0.85)):
        i = int(share * (len(h.t) - 1))
        scene_axes(ax, scenes["mixed"])
        for o, track in zip(scenes["mixed"].obstacles, h.obstacle_tracks):
            shape = o.with_signature(track[i])
            ax.add_patch(obstacle_patch(shape, color=RED, alpha=0.35, lw=0))
            if o.motion is not None:
                n = track.shape[1] // 2
                centre = lambda s: s[:2] if track.shape[1] == 3 else 0.5 * (s[:n] + s[n:])
                v = (centre(track[i]) - centre(track[i - 1])) / scenario.DT
                ax.annotate("", centre(track[i]) + v, centre(track[i]), arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
        ax.plot(*h.x[:i + 1, :2].T, color=BLUE)
        ax.add_patch(plt.Circle(h.x[i, :2], scenario.DRONE_RADIUS, color=BLUE, alpha=0.6, lw=0, zorder=5))
        ax.set_title(f"t = {h.t[i]:.1f} s")
    for ax in axes[1:]: ax.set_ylabel("")
    fig.tight_layout(); save(fig, "moving_ideal")

    # 4. quadrotor: step response, and the same flight with both models
    q = QuadrotorVehicle(2, scenario.DT, np.zeros(4), scenario.IMU_SUBSTEPS)
    nav = PerfectNavigation(); nav.start(q, [])
    t, achieved, tilt = [], [], []
    for k in range(60):
        command = np.array([2.0 if k >= 10 else 0.0, 0.0])
        before = q.x[2]
        q.step(command, None, nav)
        t.append((k - 9) * scenario.DT); achieved.append((q.x[2] - before) / scenario.DT)
        tilt.append(-np.degrees(np.arctan2(q.R[1, 0], q.R[0, 0])))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), width_ratios=(1, 1, 1.5))
    axes[0].step(t, [2.0 if x > 0 else 0.0 for x in t], where="pre", color=GREY, lw=1.2, ls="--", label="commanded")
    axes[0].plot(t, achieved, color=BLUE, label="achieved"); axes[0].legend(loc="lower right")
    axes[0].set_ylabel("horizontal acceleration [m/s$^2$]"); axes[0].set_xlabel("time [s]")
    axes[1].plot(t, tilt, color=BLUE); axes[1].set_ylabel("tilt angle [deg]"); axes[1].set_xlabel("time [s]")
    ax = axes[2]
    scene_axes(ax, scenes["two_balls"])
    for o in scenes["two_balls"].obstacles: ax.add_patch(obstacle_patch(o, color=RED, alpha=0.35, lw=0))
    a = quiet(scene_name="two_balls", planner_name="straight", **ideal)
    b = quiet(scene_name="two_balls", planner_name="straight", model_name="quadrotor", sensing="ideal")
    ax.plot(*a.x[:, :2].T, color=ORANGE, label="double integrator"); ax.plot(*b.x[:, :2].T, color=BLUE, label="quadrotor")
    for i in range(0, len(b.t), 45): draw_quadrotor(ax, b.x[i, :2], b.R[i])
    ax.legend(loc="upper left"); fig.tight_layout(); save(fig, "quadrotor")
    lag = next(x for x, y in zip(t, achieved) if y >= 0.63 * 2)

    # 5. what the drone believes
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (name, share) in zip(axes, (("cup", 0.45), ("mixed", 0.15), ("random_balls", 0.4))):
        h = quiet(scene_name=name, planner_name="astar", model_name="quadrotor", sensing="noisy", seed=0)
        i = int(share * (len(h.t) - 1)); belief = h.nav[i]
        scene_axes(ax, scenes[name])
        for o, track in zip(scenes[name].obstacles, h.obstacle_tracks):
            ax.add_patch(obstacle_patch(o.with_signature(track[i]), color=RED, alpha=0.2, lw=0))
        ax.plot(*h.x[:i + 1, :2].T, color=BLUE, lw=1.4)
        ax.plot(*belief["map"].T, "s", color="0.35", ms=1.6); ax.plot(*belief["scan"].T, ".", color=ORANGE, ms=2)
        for ball in belief["balls"]:
            ax.add_patch(obstacle_patch(ball, fill=False, color=INK, lw=1.2, ls="-" if ball.moving else ":"))
            if ball.moving: ax.annotate("", ball.center + ball.velocity, ball.center, arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        draw_quadrotor(ax, h.x[i, :2], h.R[i]); ax.set_title(f"{name.replace('_', ' ')}, t = {h.t[i]:.1f} s")
    for ax in axes[1:]: ax.set_ylabel("")
    fig.legend(handles=[Patch(color=RED, alpha=0.2, lw=0, label="true obstacle"), Line2D([], [], color=ORANGE, marker=".", ls="", label="LiDAR scan"),
                        Line2D([], [], color="0.35", marker="s", ms=3, ls="", label="map"), Line2D([], [], color=INK, lw=1.2, label="tracked, moving"),
                        Line2D([], [], color=INK, lw=1.2, ls=":", label="tracked, static"), Line2D([], [], color=BLUE, label="flown path")],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.07), columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout(); save(fig, "perception")

    # 6. EKF errors against its own uncertainty (last flight above: random_balls)
    e = np.column_stack([h.x - h.x_hat, attitude_errors(h)])
    std = np.sqrt(np.array([np.diag(r["P"])[:5] for r in h.nav]))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, k, title, scale in zip(axes, (0, 2, 4), ("position error, x [m]", "velocity error, x [m/s]", "tilt error [deg]"), (1, 1, np.degrees(1))):
        ax.fill_between(h.t, -2 * scale * std[:, k], 2 * scale * std[:, k], color=BLUE, alpha=0.18, lw=0, label=r"filter's own $\pm 2\sigma$")
        ax.plot(h.t, scale * e[:, k], color=BLUE, lw=1.4, label="actual error"); ax.set_title(title); ax.set_xlabel("time [s]")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2); fig.tight_layout(); save(fig, "ekf")
    return [f"\nQUADROTOR STEP RESPONSE  63% of the commanded acceleration after {lag:.2f} s"]


def figures_3d():
    from plotting import draw_obstacle_3d
    plt = style()
    fig = plt.figure(figsize=(7.2, 3.5))
    for k, (name, share) in enumerate((("window", 1.0), ("random_balls", 0.5))):
        scene = scenario.SCENES[name]
        h = quiet(scene_name=name, planner_name="astar", model_name="quadrotor", sensing="noisy", seed=0)
        i = int(share * (len(h.t) - 1))
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        low, high = map(np.asarray, scene.bounds)
        for o, track in zip(scene.obstacles, h.obstacle_tracks):
            draw_obstacle_3d(ax, o.with_signature(track[i]), color=RED, alpha=0.18)
        if share < 1: ax.plot(*h.nav[i]["scan"].T, ".", color=ORANGE, ms=2)
        ax.plot(*h.x[:i + 1, :3].T, color=BLUE, lw=2)
        ax.plot(*h.x[:i + 1, :2].T, np.full(i + 1, low[2]), color="0.6", lw=1)
        ax.plot(*h.x[i, :3, None], "o", color=BLUE, ms=6)
        ax.plot(*scene.start[:, None], "o", color="#008a17", ms=5); ax.plot(*scene.goal[:, None], "*", color=RED, ms=11)
        ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1]); ax.set_zlim(low[2], high[2]); ax.set_box_aspect(high - low)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]"); ax.view_init(22, -125)
        ax.set_title(f"{name.replace('_', ' ')}, t = {h.t[i]:.1f} s")
    fig.tight_layout(); save(fig, "flight_3d")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    if D == 3:
        figures_3d()
        with ProcessPoolExecutor(WORKERS // 2) as pool:
            print("\n".join(tables(pool)))
        sys.exit()
    other = subprocess.Popen([sys.executable, __file__], env={**os.environ, "DRONE_DIM": "3"}, stdout=subprocess.PIPE, text=True)
    lines, flights = controller_table()
    lines += figures_2d(flights)
    with ProcessPoolExecutor(max(1, WORKERS - WORKERS // 2)) as pool:
        lines += tables(pool)
    lines += other.communicate()[0].splitlines()
    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
