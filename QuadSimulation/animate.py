"""Render the flight as a GIF: drone, trail, obstacles (static or moving), what the planner explored, and the CBF boundary.
With SENSING = "noisy" the truth is drawn faintly and the drone's belief on top of it: the newest lidar scan, the map,
the balls it tracks (with velocity arrows) and where it thinks it is."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from plotting import obstacle_patch, obstacle_center_track, draw_search
from scenario import run_scenario, DIM, START, GOAL, OBSTACLES, BOUNDS, DRONE_RADIUS, SAFETY_MARGIN, SENSING, MODEL

assert DIM == 2, "the animation is 2D only (see animate_3d.py for 3D)"
STRIDE = 2          # draw every 2nd step (0.04 s per frame at dt=0.02)
model, hist = run_scenario()
frames = list(range(0, len(hist.t), STRIDE)) + [len(hist.t) - 1]
active = np.linalg.norm(hist.a_safe - hist.a_nom, axis=1) > 1e-3        # is the CBF modifying the command?
moving = any(o.motion is not None for o in OBSTACLES)
noisy = SENSING == "noisy"

fig, ax = plt.subplots(figsize=(9.5, 6))
fig.subplots_adjust(left=0.08, right=0.72)
(xl, yl), (xh, yh) = BOUNDS
ax.set_xlim(xl, xh); ax.set_ylim(yl, yh); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]" if MODEL == "quadrotor" else "y [m]")

handles = []
if not moving and not noisy:                     # a moving scene has no single planned path or search tree to show (it replans all the time)
    draw_search(ax, hist.plan_info)
    handles.append(Line2D([], [], color="k", ls="--", lw=1, label="planned path"))
for proto, track in zip(OBSTACLES, hist.obstacle_tracks):
    if proto.motion is not None:   # faint line along the path of each moving obstacle's center
        ax.plot(*obstacle_center_track(proto, track)[:, :2].T, ":", color="tab:red", alpha=0.35, lw=1)
ax.plot(*START, "go"); ax.plot(*GOAL, "r*", ms=14)

trail, = ax.plot([], [], color="tab:blue", lw=1.5)
drone = Circle(START, DRONE_RADIUS, color="tab:blue", alpha=0.6, zorder=5); ax.add_patch(drone)
body, = ax.plot([], [], color="k", lw=2, zorder=8)      # the quadrotor's arms, to show its tilt
title = ax.set_title("")
handles += [Line2D([], [], marker="o", color="g", ls="", label="start"), Line2D([], [], marker="*", color="r", ls="", ms=12, label="goal"),
            Patch(color="tab:red", alpha=0.5, label="obstacle"),
            Line2D([], [], color="tab:blue", lw=1.5, label="flown path")]
if noisy:
    map_dots, = ax.plot([], [], "s", color="0.35", ms=3, zorder=3)
    scan_dots, = ax.plot([], [], ".", color="tab:orange", ms=3, zorder=4)
    gps_dot, = ax.plot([], [], "x", color="tab:purple", ms=7, zorder=6)
    estimate, = ax.plot([], [], "+", color="k", ms=10, mew=1.5, zorder=7)
    handles += [Line2D([], [], marker="+", color="k", ls="", ms=9, label="EKF estimate"),
                Line2D([], [], marker="x", color="tab:purple", ls="", label="last GPS fix"),
                Line2D([], [], marker=".", color="tab:orange", ls="", label="lidar scan"),
                Line2D([], [], marker="s", color="0.35", ls="", ms=3, label="map"),
                Line2D([], [], color="tab:green", lw=1.5, label="tracked, static"),
                Line2D([], [], color="tab:red", lw=1.5, label="tracked, moving (arrow: 1 s)")]
else:
    handles.append(Line2D([], [], color="tab:gray", ls="--", lw=1, label="CBF boundary (drone centre)"))
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)     # outside the plot

obstacle_artists = []              # redrawn every frame, because obstacles may have moved


def draw(i):
    for artist in obstacle_artists:
        artist.remove()
    obstacle_artists.clear()
    for proto, track in zip(OBSTACLES, hist.obstacle_tracks):
        shape = proto.with_signature(track[i])                 # the obstacle as it was at step i
        obstacle_artists.append(ax.add_patch(obstacle_patch(shape, color="tab:red", alpha=0.2 if noisy else 0.5)))
        if noisy:
            continue
        obstacle_artists.append(ax.add_patch(obstacle_patch(shape, DRONE_RADIUS + SAFETY_MARGIN, fill=False, ls="--", lw=1,
                                                            color="tab:red" if active[i] else "tab:gray")))
    if noisy:
        belief = hist.nav[i]
        map_dots.set_data(*belief["map"].T); scan_dots.set_data(*belief["scan"].T)
        gps_dot.set_data(*belief["gps"][:2, None]); estimate.set_data(*hist.x_hat[i, :2, None])
        for ball in belief["balls"]:
            color = "tab:red" if ball.moving else "tab:green"
            obstacle_artists.append(ax.add_patch(obstacle_patch(ball, fill=False, lw=1.5, color=color, zorder=5)))
            if ball.moving:
                obstacle_artists.append(ax.annotate("", ball.center + ball.velocity, ball.center, zorder=6,
                                                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5)))
    drone.center = hist.x[i, :2]
    if MODEL == "quadrotor":
        arm = hist.R[i] @ np.array([DRONE_RADIUS, 0.0])
        body.set_data(*np.stack([hist.x[i, :2] - arm, hist.x[i, :2] + arm], axis=1))
    trail.set_data(*hist.x[:i + 1, :2].T)
    title.set_text(f"t = {hist.t[i]:.1f} s   gap to obstacle = {hist.clearance[i]:.2f} m   "
                   f"{'CBF ACTIVE' if active[i] else 'CBF idle'}")


FuncAnimation(fig, draw, frames=frames).save("drone.gif", writer=PillowWriter(fps=25))
print("saved drone.gif")
