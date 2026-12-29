"""Render a 3D flight as an mp4 with a chase camera (needs opencv-python: pip install opencv-python).

    python animate_chase_video.py                      # quadrotor, noisy sensors, random moving balls
    python animate_chase_video.py --seed 9             # another flight (other ball motion and sensor noise)
    python animate_chase_video.py --distance 6         # camera further away, shows more of the balls
    python animate_chase_video.py --still 3.0          # only save one frame, at t = 3 s, as a png

Unlike animate_3d.py (matplotlib) this draws true perspective, solid shaded balls and a detailed quadrotor.
Red balls are the TRUE obstacles. The rings show what the drone BELIEVES from its lidar: orange = tracked as moving,
green = tracked as static. Small yellow dots are the newest lidar scan. The drone is drawn at its true position and tilt.
A ball that comes between the camera and the drone is drawn see-through. The video plays in real time.
Windows' encoder writes a large file (about 60 MB for 12 s), so recompress it before sharing.
"""
import argparse
import os
from multiprocessing import Pool
os.environ["DRONE_DIM"] = "3"                 # must be set before scenario is imported
import cv2
import numpy as np
from scenario import run_scenario, SCENES, DRONE_RADIUS, DT
from sets import Ball

WIDTH, HEIGHT, FOV = 1280, 720, 62            # picture size [px], horizontal field of view [deg]
BEHIND, ABOVE, AHEAD = 3.3, 1.0, 1.5         # camera position relative to the drone, and how far ahead it looks [m]
HEADING_LAG, POSITION_LAG = 0.9, 0.12         # camera smoothing time constants [s]
GOAL_PULL = 1.0                               # pulls the camera heading towards the goal [m/s], so dodges do not spin it around
SKY_TOP, SKY_LOW, FLOOR = np.array([150, 112, 78.]), np.array([236, 224, 212.]), np.array([196, 190, 184.])   # BGR
BALL, LIGHT = np.array([62, 66, 214.]), np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])
SKY_TOP, SKY_LOW, FLOOR, BALL, LIGHT = (c.astype(np.float32) for c in (SKY_TOP, SKY_LOW, FLOOR, BALL, LIGHT))
FOCAL = float(WIDTH / 2 / np.tan(np.radians(FOV / 2)))
NEAR = 0.15
AA = cv2.LINE_AA
BAND = 24                                     # rows computed at a time: small arrays stay in the processor cache, which is much faster


class Camera:
    def __init__(self, position, target):
        self.o = position
        f = (target - position) / np.linalg.norm(target - position)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
        self.M = np.stack([r, np.cross(r, f), f])                 # rows: right, up, forward

    def project(self, points):
        """Pixels (n, 2) and depths (n,) of world points."""
        q = (np.atleast_2d(points) - self.o) @ self.M.T
        z = np.maximum(q[:, 2], 1e-6)
        return np.stack([WIDTH / 2 + FOCAL * q[:, 0] / z, HEIGHT / 2 - FOCAL * q[:, 1] / z], axis=1), q[:, 2]

    def rays(self, y0=0, y1=HEIGHT, x0=0, x1=WIDTH):
        """World directions through the pixels of a window, scaled so that their depth is 1."""
        x = ((np.arange(x0, x1) - WIDTH / 2) / FOCAL)[None, :, None].astype(np.float32)
        y = ((HEIGHT / 2 - np.arange(y0, y1)) / FOCAL)[:, None, None].astype(np.float32)
        right, up, forward = self.M.astype(np.float32)
        return x * right + y * up + forward


def polyline(img, cam, points, color, width, closed=False, fill=False):
    px, depth = cam.project(points)
    if (depth < NEAR).any() or np.abs(px).max() > 2e4:
        return
    px = np.round(px * 16).astype(np.int32)
    if fill:
        cv2.fillPoly(img, [px], color, AA, 4)
    else:
        cv2.polylines(img, [px], closed, color, width, AA, 4)


def draw_background(cam, floor_z, balls, drone):
    return np.vstack([background_rows(cam, floor_z, balls, drone, y, min(y + BAND, HEIGHT)) for y in range(0, HEIGHT, BAND)])


def background_rows(cam, floor_z, balls, drone, y0, y1):
    rays, eye, floor_z = cam.rays(y0, y1), [float(c) for c in cam.o], float(floor_z)      # plain floats keep the arrays in single precision
    dz = rays[..., 2]
    up = np.clip(dz / np.linalg.norm(rays, axis=-1), 0, 0.6)[..., None] / 0.6
    img = SKY_LOW + (SKY_TOP - SKY_LOW) * up
    rows = np.where((dz < -1e-3).any(axis=1))[0]
    if len(rows):
        s = slice(rows[0], None)
        d = np.minimum(dz[s], -1e-3)
        t = (floor_z - eye[2]) / d                                 # depth at which the ray meets the floor
        x, y = eye[0] + t * rays[s][..., 0], eye[1] + t * rays[s][..., 1]
        size = t / FOCAL * np.maximum(1, t / abs(floor_z - eye[2]) * 0.6)       # floor metres per pixel (roughly)
        shade = np.ones_like(t)
        for g in (x, y):                                          # 1 m grid, faded where it is finer than the pixels
            line = np.clip(1.5 - np.abs(g - np.round(g)) / np.maximum(size, 0.006), 0, 1)
            shade -= 0.17 * line * np.clip(1 - size / 0.2, 0, 1)
        for c, r, dark in [(b.center.tolist(), float(b.radius), 0.3) for b in balls] + [(drone.tolist(), DRONE_RADIUS, 0.45)]:
            shade *= 1 - dark * np.clip((r * 1.08 - np.hypot(x - c[0], y - c[1])) / (0.16 * r) + 0.5, 0, 1)
        haze = np.exp(-t / 22)[..., None] * (dz[s] < -1e-3)[..., None]
        img[s] = img[s] * (1 - haze) + FLOOR * shade[..., None] * haze
    return img.clip(0, 255).astype(np.uint8)


def draw_ball(img, cam, center, radius, alpha):
    rel, radius, alpha = (center - cam.o).astype(np.float32), float(radius), float(alpha)
    depth = float(cam.M[2] @ rel)
    if np.linalg.norm(rel) < radius + 0.05 or depth < -radius or alpha < 0.02:
        return
    x0, x1, y0, y1 = 0, WIDTH, 0, HEIGHT
    if depth > radius + NEAR:
        (px, py), size = cam.project(center)[0][0], 1.6 * FOCAL * radius / (depth - radius) + 3
        x0, x1 = int(np.clip(px - size, 0, WIDTH)), int(np.clip(px + size, 0, WIDTH))
        y0, y1 = int(np.clip(py - size, 0, HEIGHT)), int(np.clip(py + size, 0, HEIGHT))
        if x0 >= x1 or y0 >= y1:
            return
    for y in range(y0, y1, BAND):
        ball_rows(img, cam, rel, radius, alpha, x0, x1, y, min(y + BAND, y1))


def ball_rows(img, cam, rel, radius, alpha, x0, x1, y0, y1):
    d = cam.rays(y0, y1, x0, x1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    b = d @ rel
    miss = np.sqrt(np.maximum(rel @ rel - b ** 2, 0))              # distance from the ray to the ball's centre
    cover = np.clip((radius - miss) * FOCAL / np.maximum(b, NEAR) + 0.5, 0, 1) * (b > 0)
    hit = b - np.sqrt(np.maximum(radius ** 2 - miss ** 2, 0))
    n = (hit[..., None] * d - rel) / radius
    diffuse = np.clip(n @ LIGHT, 0, 1)
    shine = np.clip((n @ LIGHT) * 2 * (-(n * d).sum(-1)) + d @ LIGHT, 0, 1) ** 28
    color = BALL * (0.42 + 0.68 * diffuse)[..., None] + 90 * shine[..., None]
    a = (cover * alpha)[..., None]
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + color * a).clip(0, 255)


def draw_belief(img, cam, ball):
    """Outline, as seen from the camera, of a ball the drone believes in."""
    if not isinstance(ball, Ball):
        return
    v = cam.o - ball.center
    d = np.linalg.norm(v)
    if d < ball.radius + 0.4:
        return
    u = np.cross(v, [0, 0, 1.0]); u /= np.linalg.norm(u)
    w = np.cross(v / d, u)
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)[:, None]
    ring = ball.center + v * (ball.radius / d) ** 2 + ball.radius * np.sqrt(1 - (ball.radius / d) ** 2) * (np.cos(a) * u + np.sin(a) * w)
    polyline(img, cam, ring, (0, 165, 255) if ball.moving else (90, 200, 60), 2, closed=True)


def draw_quadrotor(img, cam, p, R, t):
    """Four arms and rotors inside the DRONE_RADIUS sphere used by the simulation, tilted with the body."""
    hub, blade = 0.64 * DRONE_RADIUS, 0.36 * DRONE_RADIUS
    world = lambda pts: p + np.atleast_2d(pts) @ R.T
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    circle = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
    scale = FOCAL / max(cam.project(p)[1][0], NEAR)               # pixels per metre at the drone
    tips = [hub * np.array([np.cos(q), np.sin(q), 0]) for q in np.radians([45, 135, 225, 315])]
    for tip in sorted(tips, key=lambda q: -cam.project(world(q))[1][0]):          # far arms first
        polyline(img, cam, world([0 * tip, tip]), (45, 40, 38), max(2, int(0.032 * scale)))
        polyline(img, cam, world([tip, tip + [0, 0, 0.045]]), (30, 30, 30), max(2, int(0.035 * scale)))
        disc = world(tip + [0, 0, 0.05] + blade * circle)
        layer = img.copy()
        front = tip[0] > 0
        polyline(layer, cam, disc, (60, 120, 250) if front else (225, 165, 90), 1, fill=True)      # front rotors orange
        cv2.addWeighted(layer, 0.5, img, 0.5, 0, dst=img)
        polyline(img, cam, disc, (40, 80, 200) if front else (150, 95, 40), 2, closed=True)
        spin = np.array([np.cos(38 * t), np.sin(38 * t), 0]) * blade
        polyline(img, cam, world([tip + [0, 0, 0.05] - spin, tip + [0, 0, 0.05] + spin]), (50, 50, 50), 2)
    body = 0.085 * np.array([[1.3, .8, 0], [1.3, -.8, 0], [-1.3, -.8, 0], [-1.3, .8, 0]])
    for z, c in ((-0.03, (35, 32, 30)), (0.0, (55, 50, 47)), (0.035, (92, 86, 80))):
        polyline(img, cam, world(body + [0, 0, z]), c, 1, fill=True)


def camera_path(hist, goal, behind=BEHIND):
    """A smooth chase: behind the filtered direction of travel, looking ahead of the drone. Climbs and descents are
    followed at a reduced angle, so the camera never looks straight up or down."""
    p, v = hist.x[:, :3], hist.x[:, 3:6]
    flatten = np.array([1, 1, 0.6])
    first = (goal - p[0]) * flatten
    h, at, cams = first / np.linalg.norm(first), p[0].copy(), []
    for pi, vi in zip(p, v):
        to_goal = (goal - pi) * flatten
        d = np.linalg.norm(to_goal)
        if d > 1.0:                                               # near the goal the direction is meaningless: keep the last
            want = vi * flatten + GOAL_PULL * to_goal / d
            h = h + DT / HEADING_LAG * (want / max(np.linalg.norm(want), 0.6) - h)
            h /= np.linalg.norm(h)
        at += DT / (POSITION_LAG + DT) * (pi - at)
        cams.append(Camera(at - behind * h + [0, 0, ABOVE * behind / BEHIND], at + AHEAD * h + [0, 0, 0.05]))
    return cams


def text(img, s, xy, size=0.62, color=(40, 34, 30), weight=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_DUPLEX, size, color, weight, AA)


def draw_hud(img, hist, i, active):
    img[:44] = (img[:44] * 0.25 + 255 * 0.75).astype(np.uint8)
    tilt = np.degrees(np.arccos(np.clip(hist.R[i, 2, 2], -1, 1)))
    for x, s in ((20, f"t = {hist.t[i]:4.1f} s"), (185, f"speed {np.linalg.norm(hist.x[i, 3:6]):.1f} m/s"),
                 (385, f"tilt {tilt:2.0f} deg"), (550, f"nearest ball {hist.clearance[i]:.2f} m")):
        text(img, s, (x, 29))
    text(img, "CBF ACTIVE" if active else "CBF idle", (1120, 29), color=(30, 60, 210) if active else (120, 120, 120))
    img[-38:] = (img[-38:] * 0.25 + 255 * 0.75).astype(np.uint8)
    y = HEIGHT - 13
    cv2.circle(img, (28, y - 6), 9, BALL.tolist(), -1, AA); text(img, "true ball", (46, y), 0.52)
    cv2.circle(img, (168, y - 6), 9, (0, 165, 255), 2, AA); text(img, "drone's estimate: moving", (186, y), 0.52)
    cv2.circle(img, (438, y - 6), 9, (90, 200, 60), 2, AA); text(img, "drone's estimate: static", (456, y), 0.52)
    cv2.circle(img, (700, y - 6), 3, (0, 235, 255), -1, AA); text(img, "lidar hit", (712, y), 0.52)
    cv2.line(img, (812, y - 6), (838, y - 6), (190, 110, 30), 3, AA); text(img, "flown path", (846, y), 0.52)
    cv2.drawMarker(img, (972, y - 6), (40, 140, 40), cv2.MARKER_STAR, 16, 2, AA); text(img, "goal", (988, y), 0.52)


def draw_frame(hist, i, cam, scene, active):
    p = hist.x[i, :3]
    balls = [o.with_signature(track[i]) for o, track in zip(scene.obstacles, hist.obstacle_tracks)]
    img = draw_background(cam, scene.bounds[0][2], balls, p)
    depth = lambda q: cam.project(q)[1][0]
    items = []                                                    # (depth, draw function), drawn from far to near
    for b in balls:
        rel = b.center - cam.o                                     # how much does it hide the drone?
        to_drone = p - cam.o
        along = np.clip(rel @ to_drone / (to_drone @ to_drone), 0, 1)
        beside = np.linalg.norm(rel - along * to_drone) - b.radius
        in_front = np.clip((np.linalg.norm(to_drone) - np.linalg.norm(rel)) / 0.5 + 0.5, 0, 1)
        alpha = 1 - 0.78 * in_front * np.clip(1 - beside / 0.6, 0, 1)
        items.append((depth(b.center), lambda b=b, a=alpha: draw_ball(img, cam, b.center, b.radius, a)))
    path = np.vstack([hist.x[:i:5, :3], p])
    for a, b in zip(path[:-1], path[1:]):
        items.append((depth(a), lambda a=a, b=b: polyline(img, cam, [a, b], (190, 110, 30), 3)))
    goal_px, goal_depth = cam.project(scene.goal)
    if goal_depth[0] > NEAR:
        size = int(np.clip(0.4 * FOCAL / goal_depth[0], 12, 90))
        items.append((goal_depth[0], lambda: cv2.drawMarker(img, tuple(int(q) for q in goal_px[0]), (40, 140, 40), cv2.MARKER_STAR, size, 3, AA)))
    items.append((depth(p), lambda: draw_quadrotor(img, cam, p, hist.R[i], hist.t[i])))
    for _, draw in sorted(items, key=lambda item: -item[0]):
        draw()
    if hist.nav[i] is not None:
        if len(hist.nav[i]["scan"]):
            for (x, y), z in zip(*cam.project(hist.nav[i]["scan"])):
                if z > NEAR and 0 <= x < WIDTH and 0 <= y < HEIGHT:
                    cv2.circle(img, (int(x), int(y)), 2, (0, 235, 255), -1, AA)
        for ball in hist.nav[i]["balls"]:
            draw_belief(img, cam, ball)
    draw_hud(img, hist, i, active)
    return img


def _init_worker(*shared):
    global SHARED
    SHARED = shared
    cv2.setNumThreads(1)


def _worker_frame(i):
    hist, cams, scene, active = SHARED
    return draw_frame(hist, i, cams[i], scene, active[i])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="random_balls")            # ball scenes only
    ap.add_argument("--planner", default="astar")
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--distance", type=float, default=BEHIND, help="how far behind the drone the camera flies [m]")
    ap.add_argument("--still", type=float, nargs="*", help="save only the frames at these times [s]")
    ap.add_argument("--out", default="drone_3d_chase.mp4")
    args = ap.parse_args()
    scene = SCENES[args.scene]
    if not all(isinstance(o, Ball) for o in scene.obstacles):
        raise SystemExit("This script only draws balls; use animate_3d.py for scenes with walls.")
    _, hist = run_scenario(planner_name=args.planner, scene_name=args.scene, seed=args.seed, model_name="quadrotor", sensing="noisy")
    active = np.linalg.norm(hist.a_safe - hist.a_nom, axis=1) > 1e-3
    cams = camera_path(hist, scene.goal, args.distance)
    if args.still:
        for t in args.still:
            i = min(int(round(t / DT)), len(hist.t) - 1)
            name = os.path.splitext(args.out)[0] + f"_{t:g}s.png"
            cv2.imencode(".png", draw_frame(hist, i, cams[i], scene, active[i]))[1].tofile(name)
            print("saved", name)
    else:
        video = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), round(1 / DT), (WIDTH, HEIGHT))
        if not video.isOpened():
            raise SystemExit("OpenCV could not open an H.264 encoder on this computer.")
        with Pool(min(4, os.cpu_count() or 1), _init_worker, (hist, cams, scene, active)) as pool:
            for frame in pool.imap(_worker_frame, range(len(hist.t)), chunksize=4):      # in order, on up to 4 cores
                video.write(frame)
        for _ in range(round(1 / DT)):                            # hold the last frame for a second
            video.write(frame)
        video.release()
        print("saved", args.out)
