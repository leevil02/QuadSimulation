"""What does it cost to replace perfect knowledge by sensors? Ideal world (Part 1) vs noisy GPS + IMU + lidar (Part 2):
same scenes, same planner, same controller, same safety filter, several seeds. Runs in parallel, takes about a minute.
Prints flight results, then how good the estimates were, and saves sensing_comparison.png (DIM = 2).

  gap         true distance between drone and nearest obstacle (smallest of all runs)
  goal error  true distance to the goal when the drone believed it had arrived (it aims for GOAL_TOL)
  NEES        squared estimation error of [p, v, attitude] in units of the EKF's own covariance. If the filter is honest
              about its uncertainty this averages the number of states compared (quadrotor: 5 in 2D, 9 in 3D).
              Much more = overconfident.
  obstacles   error of the tracked center / velocity of moving obstacles; "phantom" = share of moving tracks with no
              moving obstacle within 1 m
"""
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import scenario
from sensors import log_rotation

PLANNER, SEEDS = "astar", range(10)


def attitude_errors(h):
    """Attitude error at every step as a rotation vector in radians: 1 number (2D, or heading only) or 3."""
    d = scenario.DIM
    n = (len(h.nav[0]["P"]) - 3 * d) // 2
    return np.array([log_rotation(r["R"].T @ R, n) for r, R in zip(h.nav, h.R)])


def true_velocity(track, i, d, w=2):
    """Center velocity of an obstacle at step i, from its recorded signature."""
    center = track[:, :d] if track.shape[1] == d + 1 else 0.5 * (track[:, :d] + track[:, d:])
    a, b = max(i - w, 0), i
    return center[i], (center[b] - center[a]) / (max(b - a, 1) * scenario.DT)


def estimation_errors(scene, h):
    d = scenario.DIM
    err = np.column_stack([h.x - h.x_hat, attitude_errors(h)])
    n = err.shape[1]
    nees = [e @ np.linalg.solve(r["P"][:n, :n], e) for e, r in zip(err, h.nav)]
    pos, vel, tracks, phantoms = [], [], 0, 0
    movers = [t for o, t in zip(scene.obstacles, h.obstacle_tracks) if o.motion is not None]
    for i in range(10, len(h.t), 5):
        truth = [true_velocity(t, i, d) for t in movers]
        for ball in (b for b in h.nav[i]["balls"] if b.moving):
            tracks += 1
            near = [(np.linalg.norm(ball.center - c), np.linalg.norm(ball.velocity - v)) for c, v in truth]
            best = min(near, default=(np.inf, 0))
            if best[0] > 1.0:
                phantoms += 1
            else:
                pos.append(best[0]); vel.append(best[1])
    return dict(err=err, nees=np.mean(nees), pos=pos, vel=vel, tracks=tracks, phantoms=phantoms)


def fly(job):
    name, sensing, seed = job
    with contextlib.redirect_stdout(io.StringIO()):
        _, h = scenario.run_scenario(scene_name=name, planner_name=PLANNER, sensing=sensing, seed=seed, max_time=30)
    out = dict(reached=h.reached, collided=h.collided, t=h.t[-1], gap=h.clearance.min(), final=h.final_error)
    if sensing == "noisy":
        out.update(estimation_errors(scenario.SCENES[name], h))
    return out


def rms(x):
    return np.sqrt(np.mean(np.square(x))) if len(x) else np.nan


def plot(filename="sensing_comparison.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import draw_obstacle_trails
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, name in zip(axes[0], ("cup", "wall", "random_balls")):             # flown paths, and the final map
        scene = scenario.SCENES[name]
        _, ideal = scenario.run_scenario(scene_name=name, planner_name=PLANNER, sensing="ideal")
        _, h = scenario.run_scenario(scene_name=name, planner_name=PLANNER, sensing="noisy")
        draw_obstacle_trails(ax, scene.obstacles, h)
        ax.plot(*h.nav[-1]["map"].T, "s", color="0.35", ms=2, label="lidar map at the end")
        ax.plot(*ideal.x[:, :2].T, color="tab:gray", ls="--", label="flown, ideal")
        ax.plot(*h.x[:, :2].T, color="tab:blue", label="flown, noisy")
        ax.plot(*np.array([r["gps"][:2] for r in h.nav[::10]]).T, "x", color="tab:purple", ms=4, alpha=0.6, label="GPS fixes")
        ax.plot(*scene.start, "go"); ax.plot(*scene.goal, "r*", ms=12)
        (xl, yl), (xh, yh) = scene.bounds
        ax.set_xlim(xl, xh); ax.set_ylim(yl, yh); ax.set_aspect("equal"); ax.set_title(f"{name} (seed 0)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    e = estimation_errors(scene, h)["err"]                                     # EKF errors of the last run (random_balls)
    std = np.sqrt(np.array([np.diag(r["P"]) for r in h.nav]))
    for ax, k, title, unit in zip(axes[1], (0, 2, 4), ("position error, x", "velocity error, x", "attitude error"),
                                  ("m", "m/s", "deg")):
        scale = np.degrees(1) if unit == "deg" else 1.0
        ax.fill_between(h.t, -2 * scale * std[:, k], 2 * scale * std[:, k], color="tab:blue", alpha=0.2, label="EKF's own 2 sigma")
        ax.plot(h.t, scale * e[:, k], color="tab:blue", label="actual error")
        ax.set_title(f"{title} (random_balls)"); ax.set_xlabel("t [s]"); ax.set_ylabel(unit); ax.grid(alpha=0.3)
    axes[1, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(filename, dpi=100)
    print("saved", filename)


if __name__ == "__main__":
    d = scenario.DIM
    jobs = [(name, sensing, seed) for name in scenario.SCENES for sensing in ("ideal", "noisy") for seed in SEEDS]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) * 3 // 4)) as pool:
        results = dict(zip(jobs, pool.map(fly, jobs)))
    print(f"planner {PLANNER}, {len(SEEDS)} seeds per row\n")
    print(f"{'scene':14s} {'world':6s} {'reached':>8s} {'collisions':>11s} {'min gap':>8s} {'mean time':>10s} {'goal error':>11s}")
    for name in scenario.SCENES:
        for sensing in ("ideal", "noisy"):
            r = [results[name, sensing, s] for s in SEEDS]
            t = [x["t"] for x in r if x["reached"]]
            print(f"{name:14s} {sensing:6s} {sum(x['reached'] for x in r):>5d}/{len(r)} {sum(x['collided'] for x in r):>8d}/{len(r)} "
                  f"{min(x['gap'] for x in r):>7.2f}m {np.mean(t) if t else np.nan:>9.1f}s {np.mean([x['final'] for x in r]):>10.2f}m")
    print(f"\n{'scene':14s} {'position':>9s} {'velocity':>10s} {'attitude':>8s} {'NEES':>5s}   obstacles: {'center':>7s} {'velocity':>10s} {'phantom':>8s}   (RMS)")
    for name in scenario.SCENES:
        r = [results[name, "noisy", s] for s in SEEDS]
        e = np.vstack([x["err"] for x in r])
        pos, vel = np.concatenate([x["pos"] for x in r]), np.concatenate([x["vel"] for x in r])
        tracks, phantoms = sum(x["tracks"] for x in r), sum(x["phantoms"] for x in r)
        line = (f"{name:14s} {rms(np.linalg.norm(e[:, :d], axis=1)):>8.2f}m {rms(np.linalg.norm(e[:, d:2 * d], axis=1)):>7.2f}m/s "
                f"{np.degrees(rms(np.linalg.norm(e[:, 2 * d:], axis=1))):>5.1f}deg {np.mean([x['nees'] for x in r]):>5.1f}")
        line += f"              {rms(pos):>6.2f}m {rms(vel):>7.2f}m/s" if len(pos) else f"              {'-':>7s} {'-':>10s}"
        print(line + (f" {100 * phantoms / tracks:>7.1f}%" if tracks else f" {'0':>8s}"))
    if d == 2:
        plot()
