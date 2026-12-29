"""Render a 3D flight as a GIF. Two camera modes (CAMERA below):

  "orbit"   a fixed view of the whole scene that swings gently (good overview).
  "chase"   third-person camera behind the drone, pointing along its velocity direction (the drone
            has no orientation in this model, so its heading is taken from its velocity).

Set DIM = 3 in scenario.py first. Pick a scene with SCENE ("two_balls", "centered_ball", "wall", "window")
and a planner with PLANNER ("rrt", "astar", "straight").
With SENSING = "noisy" the newest lidar scan is drawn as orange dots, and the balls the drone tracks in green (static) or
orange (moving), over the true obstacles in faint red.
The grey shadow on the floor shows the drone's x-y position, which helps to read depth.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scenario import run_scenario, DIM, START, GOAL, OBSTACLES, BOUNDS, DRONE_RADIUS, DT, MODEL
from plotting import draw_obstacle_3d, obstacle_center_track

if DIM != 3:
    raise SystemExit("This script needs DIM = 3 in scenario.py (the 2D animation is animate.py).")

CAMERA = "chase"          # "orbit" or "chase"
STRIDE = 3                # draw every 3rd step (0.06 s per frame at dt = 0.02)
SHOW_SEARCH = False       # True: also draw the faint RRT tree / A* cells (busy in 3D)

# orbit camera
AZIMUTH = (-150, -110)    # camera angle at the start / end of the flight [deg] (-180 = looking along +x)

# chase camera
CHASE_ELEV = 18           # camera height angle above the horizon [deg]
CHASE_VIEW = 4.5          # half-width of the region in view [m] (smaller = closer to the drone)
CHASE_BEHIND = 8.0        # distance from the camera to the point it looks at [m]; the smaller, the stronger the perspective
CHASE_ZOOM = 1.6          # magnification of the picture
CHASE_AHEAD = 2.0         # the camera looks at a point this far ahead of the drone [m] (puts the drone low in the picture)
CHASE_LAG = 0.6           # time constant of the camera's heading smoothing [s] (larger = calmer camera)
MIN_SPEED = 0.3           # below this speed [m/s] the heading is frozen (velocity direction is meaningless at rest)


def smoothed_heading(velocity, first_direction, dt, tau, min_speed):
    """Unit heading vector for every step: the velocity direction, low-pass filtered. Where the drone is
    (almost) at rest the previous heading is kept. Filtering the vector avoids angle-wrap problems."""
    alpha, current = dt / (tau + dt), first_direction / np.linalg.norm(first_direction)
    heading = np.empty_like(velocity)
    for i, v in enumerate(velocity):
        speed = np.linalg.norm(v)
        if speed > min_speed:
            current = (1 - alpha) * current + alpha * v / speed
            current /= np.linalg.norm(current)
        heading[i] = current
    return heading


def camera_azimuth(heading):
    """Camera azimuth [deg] that puts the camera behind the heading. Where the heading is (almost) vertical
    the horizontal direction is undefined, so the previous azimuth is kept."""
    azim, last = np.empty(len(heading)), np.degrees(np.arctan2(-heading[0, 1], -heading[0, 0]))
    for i, h in enumerate(heading):
        if np.hypot(h[0], h[1]) > 0.2:
            last = np.degrees(np.arctan2(-h[1], -h[0]))
        azim[i] = last
    return azim


def set_camera_distance(ax, meters):
    """Put the camera `meters` away from the point it looks at. matplotlib measures the distance in widths of
    the plot box and only offers it as a private attribute in recent versions (`_dist`, older: `dist`)."""
    box_widths = meters / (2 * CHASE_VIEW)
    if hasattr(ax, "_dist"):
        ax._dist = box_widths
    else:
        ax.dist = box_widths


model, hist = run_scenario()
low, high = np.asarray(BOUNDS[0], float), np.asarray(BOUNDS[1], float)
frames = list(range(0, len(hist.t), STRIDE)) + [len(hist.t) - 1]
active = np.linalg.norm(hist.a_safe - hist.a_nom, axis=1) > 1e-3          # is the CBF modifying the command?
chase = CAMERA == "chase"

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(projection="3d")
ax.set_box_aspect((1, 1, 1) if chase else high - low)                      # true proportions
if chase:
    ax.set_axis_off()                                                      # no panes: the camera moves through the scene
    ax.set_box_aspect((1, 1, 1), zoom=CHASE_ZOOM)
    set_camera_distance(ax, CHASE_BEHIND)
    floor = Line3DCollection([[(0, 0, low[2]), (0, 0, low[2])]], colors="0.82", linewidths=0.6)   # 1 m floor grid, redrawn around the drone each frame
    ax.add_collection3d(floor)
    heading = smoothed_heading(hist.x[:, 3:6], GOAL - START, DT, CHASE_LAG, MIN_SPEED)
    azim = camera_azimuth(heading)
else:
    ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1]); ax.set_zlim(low[2], high[2])
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")

moving = any(o.motion is not None for o in OBSTACLES)
for o, track in zip(OBSTACLES, hist.obstacle_tracks):
    if o.motion is None:
        draw_obstacle_3d(ax, o, color="tab:red", alpha=0.25)                 # static: drawn once
    else:                                                                    # moving: redrawn every frame, plus its path
        ax.plot(*obstacle_center_track(o, track).T, ":", color="tab:red", alpha=0.4, lw=1)
moving_artists = []

noisy = hist.nav[0] is not None
if noisy:
    scan_dots, = ax.plot([], [], [], ".", color="tab:orange", ms=2)
info = None if moving or noisy else hist.plan_info          # a moving scene replans all the time: no single path or tree to show
if info and SHOW_SEARCH:
    if "tree" in info and len(info["tree"][0]) > 1:
        pts, parent = info["tree"]
        ax.add_collection3d(Line3DCollection(np.stack([pts[1:], pts[parent[1:]]], axis=1),
                                             colors="0.85", linewidths=0.4))
    if "expanded" in info:
        ax.scatter(*info["expanded"].T, s=1, color="0.85")
if info:
    ax.plot(*info["path"].T, "k--", lw=1)
ax.scatter(*START, color="green", s=50)
ax.scatter(*GOAL, color="red", marker="*", s=200)

trail, = ax.plot([], [], [], color="tab:blue", lw=2)
shadow, = ax.plot([], [], [], color="0.55", lw=1)
drone_shadow, = ax.plot([], [], [], "o", color="0.55", ms=5)
if chase:       # a quadrotor-like glyph: two crossed arms, four rotors, and a red nose showing the heading
    arms = [ax.plot([], [], [], color="k", lw=2)[0] for _ in range(2)]
    rotors, = ax.plot([], [], [], "o", color="tab:blue", ms=7)
    nose, = ax.plot([], [], [], color="tab:red", lw=3)
else:
    drone, = ax.plot([], [], [], "o", color="tab:blue", ms=9)
    ax.legend(handles=[Patch(color="tab:red", alpha=0.25, label="obstacle")] +
                      ([] if moving or noisy else [Line2D([], [], color="k", ls="--", lw=1, label="planned path")]) +
                      [Line2D([], [], color="tab:blue", lw=2, label="flown path"),
                       Line2D([], [], color="0.55", lw=1, label="floor shadow")],
              loc="upper left", fontsize=8)
title = ax.set_title("")


def rotate_z(v, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def draw(i):
    for artist in moving_artists:
        artist.remove()
    moving_artists.clear()
    for o, track in zip(OBSTACLES, hist.obstacle_tracks):
        if o.motion is not None:
            moving_artists.append(draw_obstacle_3d(ax, o.with_signature(track[i]), color="tab:red", alpha=0.25))
    if noisy:
        scan_dots.set_data_3d(*hist.nav[i]["scan"].T)
        for ball in hist.nav[i]["balls"]:
            moving_artists.append(draw_obstacle_3d(ax, ball, color="tab:orange" if ball.moving else "tab:green", alpha=0.2))
    p, path = hist.x[i, :3], hist.x[:i + 1, :3]
    trail.set_data_3d(path[:, 0], path[:, 1], path[:, 2])
    shadow.set_data_3d(path[:, 0], path[:, 1], np.full(len(path), low[2]))
    drone_shadow.set_data_3d([p[0]], [p[1]], [low[2]])
    if chase:
        h = heading[i]
        flat = h[:2] / max(np.hypot(*h[:2]), 1e-9)                         # heading in the horizontal plane
        ends = []
        for arm, angle in zip(arms, (45, -45)):                            # crossed arms at +-45 deg to the heading
            d = np.append(rotate_z(flat, angle) * DRONE_RADIUS, 0.0)
            if MODEL == "quadrotor":                                       # the real arms, tilted with the body
                d = hist.R[i] @ np.append(rotate_z(np.array([1.0, 0.0]), angle) * DRONE_RADIUS, 0.0)
            arm.set_data_3d(*np.stack([p - d, p + d], axis=1))
            ends += [p + d, p - d]
        rotors.set_data_3d(*np.array(ends).T)
        nose.set_data_3d([p[0], p[0] + 1.6 * DRONE_RADIUS * flat[0]], [p[1], p[1] + 1.6 * DRONE_RADIUS * flat[1]], [p[2], p[2]])
        c = p + CHASE_AHEAD * h                                            # the camera looks at this point
        ax.set_xlim(c[0] - CHASE_VIEW, c[0] + CHASE_VIEW)
        ax.set_ylim(c[1] - CHASE_VIEW, c[1] + CHASE_VIEW)
        ax.set_zlim(c[2] - CHASE_VIEW, c[2] + CHASE_VIEW)
        ax.view_init(elev=CHASE_ELEV, azim=azim[i])
        gx = np.arange(np.ceil(c[0] - CHASE_VIEW), c[0] + CHASE_VIEW)      # grid lines at whole metres only, so the
        gy = np.arange(np.ceil(c[1] - CHASE_VIEW), c[1] + CHASE_VIEW)      # floor appears to slide under the drone
        floor.set_segments([[(x, c[1] - CHASE_VIEW, low[2]), (x, c[1] + CHASE_VIEW, low[2])] for x in gx] +
                           [[(c[0] - CHASE_VIEW, y, low[2]), (c[0] + CHASE_VIEW, y, low[2])] for y in gy])
    else:
        drone.set_data_3d([p[0]], [p[1]], [p[2]])
        ax.view_init(elev=20, azim=AZIMUTH[0] + (AZIMUTH[1] - AZIMUTH[0]) * i / len(hist.t))
    title.set_text(f"t = {hist.t[i]:.1f} s   speed = {np.linalg.norm(hist.x[i, 3:]):.1f} m/s   "
                   f"gap = {hist.clearance[i]:.2f} m   {'CBF ACTIVE' if active[i] else 'CBF idle'}")


name = "drone_3d_chase.gif" if chase else "drone_3d.gif"
FuncAnimation(fig, draw, frames=frames).save(name, writer=PillowWriter(fps=16))
print("saved", name)
