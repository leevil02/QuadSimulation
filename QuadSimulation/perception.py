"""PERCEPTION: what is around me? Turns lidar scans into obstacles, in the same form Part 1 was GIVEN them.

The drone does not know how many obstacles there are, their shape, or which of them move. For every scan:

  1. Beam ranges -> points in the world frame, using the EKF's position and attitude.
  2. TRACKS: groups of points are explained by a ball (center + radius) if one fits. Each ball is followed by a small
     Kalman filter with state [center, velocity], which is where obstacle velocities come from.
     A group that no ball fits is only tracked if it is seen to MOVE; it is then wrapped in an enclosing ball.
  3. MAP: every other point goes into an occupancy grid (log-odds: hits raise it, beams passing through lower it), so
     walls of any shape are remembered as points after they go out of sight, and wrong or outdated points fade away.

How is motion recognised? By a fitted ball having a significant velocity, or by comparing with the scan of half a second
ago: points now lie where that scan saw straight through (something came), or this scan sees straight through where points
were (something left). The visible part of a wall also shifts as the drone flies, but never does either.

The planner gets balls + the whole map. The safety filter gets balls + raw points of the newest scan, whose position
RELATIVE to the drone is accurate even when the drone's absolute position estimate is off.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sets import Ball, PointCloud


# ------------------------------------------------------------------------------------------
# Fitting a ball to points on its visible side
# ------------------------------------------------------------------------------------------
def fit_ball(pts, viewpoint, range_std, r_prior, r_prior_std, min_arc=np.radians(40), check=True):
    """Gauss-Newton fit of center and radius, with a prior on the radius (weak for a new obstacle, tight for a tracked
    one). Returns (center, radius, covariance of [center, radius]) or None if the points do not look like a ball
    (check=False: always returns the best fit)."""
    d = pts.shape[1]
    mean = pts.mean(axis=0)
    away = (mean - viewpoint) / max(np.linalg.norm(mean - viewpoint), 1e-9)
    c, r = mean + 0.7 * r_prior * away, r_prior                    # the center is BEHIND the visible surface
    for _ in range(12):
        diff = pts - c
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
        J = np.column_stack([-diff / dist[:, None], -np.ones(len(pts))])
        info = J.T @ J / range_std**2
        info[d, d] += 1 / r_prior_std**2
        rhs = -J.T @ (dist - r) / range_std**2
        rhs[d] += (r_prior - r) / r_prior_std**2
        step = np.linalg.solve(info + 1e-6 * np.eye(d + 1), rhs)
        step *= min(1.0, 0.5 / np.linalg.norm(step))               # no wild jumps
        c, r = c + step[:d], r + step[d]
        if np.linalg.norm(step) < 1e-4:
            break
    cov = np.linalg.inv(info + 1e-6 * np.eye(d + 1))
    if not check:
        return c, r, cov
    if not 0.2 <= r <= 1.6 or (c - viewpoint) @ away <= 0:
        return None
    diff = pts - c
    dist = np.linalg.norm(diff, axis=1)
    if np.sqrt(np.mean((dist - r)**2)) > 1.5 * range_std:          # residual larger than the sensor noise explains
        return None
    to_viewer = (viewpoint - c) / np.linalg.norm(viewpoint - c)
    if np.arccos(np.clip(diff @ to_viewer / dist, -1, 1)).max() < min_arc:
        return None                                                # nearly flat piece: could just as well be a wall
    return c, r, cov


# ------------------------------------------------------------------------------------------
# Tracking
# ------------------------------------------------------------------------------------------
class Track:
    """Constant-velocity Kalman filter on a ball's center. Obstacles may turn at any time, modelled as random
    acceleration (`accel_std`); after a surprise (e.g. a bounce) the velocity is made uncertain again."""

    def __init__(self, center, radius, R, is_ball, accel_std=2.0, vel_std0=1.5):
        d = self.dim = len(center)
        self.s = np.concatenate([center, np.zeros(d)])
        self.P = np.zeros((2 * d, 2 * d))
        self.P[:d, :d], self.P[d:, d:] = R, vel_std0**2 * np.eye(d)
        self.radius, self.radius_std, self.is_ball = radius, 0.5, is_ball
        self.accel_std, self.vel_std0 = accel_std, vel_std0
        self.hits, self.misses, self.moving, self.slow, self.violations = 1, 0, not is_ball, 0, 0

    @property
    def center(self):    return self.s[:self.dim]
    @property
    def velocity(self):  return self.s[self.dim:]
    @property
    def confirmed(self): return self.hits >= 3

    def predict(self, dt):
        d, I = self.dim, np.eye(self.dim)
        F = np.block([[I, dt * I], [0 * I, I]])
        G = np.vstack([0.5 * dt**2 * I, dt * I])
        self.s, self.P = F @ self.s, F @ self.P @ F.T + self.accel_std**2 * G @ G.T

    def update(self, center, R):
        d = self.dim
        innovation = center - self.center
        if innovation @ np.linalg.solve(self.P[:d, :d] + R, innovation) > 12:      # manoeuvre
            self.P[d:, d:] += self.vel_std0**2 * np.eye(d)
            self.P[:d, :d] += np.outer(innovation, innovation)
        K = np.linalg.solve(self.P[:d, :d] + R, self.P[:d]).T
        self.s = self.s + K @ innovation
        self.P = self.P - K @ self.P[:d]
        self.P = 0.5 * (self.P + self.P.T)
        self.hits, self.misses = self.hits + 1, 0

    def classify(self, violating):
        """Static or moving? With hysteresis, so that it does not flicker."""
        speed = np.linalg.norm(self.velocity)
        speed_std = np.sqrt(np.linalg.eigvalsh(self.P[self.dim:, self.dim:])[-1])
        self.violations = self.violations + 1 if violating else 0
        if self.violations >= 2 or (self.is_ball and self.hits >= 4 and speed > max(0.4, 3 * speed_std)):
            self.moving, self.slow = True, 0
        elif self.moving:
            self.slow = self.slow + 1 if speed < 0.25 else 0
            if self.slow >= 10:
                self.moving = False

    def ball(self, age):
        """The obstacle now, `age` seconds after the last scan, enlarged by 2 sigma of its position."""
        velocity = self.velocity.copy() if self.moving else np.zeros(self.dim)
        pos_std = np.sqrt(np.linalg.eigvalsh(self.P[:self.dim, :self.dim])[-1])
        return Ball(self.center + velocity * age, self.radius + min(2 * pos_std, 0.3), velocity)


# ------------------------------------------------------------------------------------------
# Mapping
# ------------------------------------------------------------------------------------------
class OccupancyMap:
    HIT, PASS, LIMIT, OCCUPIED = 0.9, -0.4, 2.5, 1.0               # log-odds steps, clamp, threshold

    def __init__(self, bounds, resolution):
        self.res = resolution
        self.low = np.asarray(bounds[0], float) - 1.0
        self.shape = np.ceil((np.asarray(bounds[1], float) + 1.0 - self.low) / resolution).astype(int)
        n = int(np.prod(self.shape))
        self.logodds = np.zeros(n)
        self.mean = np.zeros((n, len(self.shape)))                 # average hit point per cell (finer than the cell itself)

    def _cells(self, pts):
        cell = np.floor((pts - self.low) / self.res).astype(int)
        inside = np.all((cell >= 0) & (cell < self.shape), axis=1)
        return np.ravel_multi_index(tuple(cell[inside].T), self.shape), inside

    def update(self, origin, directions, ranges, max_range, hit_pts):
        # beams passing through: samples along each beam, stopping short of where it hit
        t = np.arange(0.5 * self.res, max_range, 0.7 * self.res)
        beam, k = np.nonzero(t[None, :] < np.minimum(ranges, max_range)[:, None] - 1.5 * self.res)
        passed = np.zeros(len(self.logodds), bool)
        passed[self._cells(origin + directions[beam] * t[k, None])[0]] = True
        cells, inside = self._cells(hit_pts)
        hit, inverse, count = np.unique(cells, return_inverse=True, return_counts=True)
        passed[hit] = False
        self.logodds[passed] += self.PASS
        if len(hit):
            total = np.zeros((len(hit), len(self.shape)))
            np.add.at(total, inverse, hit_pts[inside])
            new = total / count[:, None]
            weight = np.where(self.logodds[hit] > 0, 0.3, 1.0)[:, None]        # a fresh cell takes the new point as it is
            self.mean[hit] += weight * (new - self.mean[hit])
            self.logodds[hit] += self.HIT
        np.clip(self.logodds, -self.LIMIT, self.LIMIT, out=self.logodds)

    def points(self):
        return self.mean[self.logodds > self.OCCUPIED]


# ------------------------------------------------------------------------------------------
# Putting it together
# ------------------------------------------------------------------------------------------
@dataclass
class Scan:
    origin: np.ndarray          # estimated drone position when it was taken
    R: np.ndarray               # estimated body-to-world rotation
    ranges: np.ndarray
    points: np.ndarray


class Perception:
    def __init__(self, lidar, bounds, dt_scan, map_res, cluster_dist, min_points=6):
        self.lidar, self.dt_scan = lidar, dt_scan                  # only the lidar's data sheet is used
        self.cluster_dist, self.min_points = cluster_dist, min_points
        self.map = OccupancyMap(bounds, map_res)
        self.tracks = []
        self.history = deque(maxlen=6)                             # recent scans; the oldest is ~0.5 s old
        self.beam_tree = cKDTree(lidar.directions)
        self.loose = np.zeros((0, len(bounds[0])))                 # points of the newest scan no ball explains
        self.points = self.loose                                   # all points of the newest scan (for plots)
        self.map_points = self.loose

    # ---- main entry, called for every scan ----------------------------------------------
    def update(self, p, R, ranges):
        d = len(p)
        world_dirs = self.lidar.directions @ R.T
        valid = np.isfinite(ranges)
        self.points = pts = p + ranges[valid, None] * world_dirs[valid]
        scan = Scan(p.copy(), R, ranges, pts)
        for track in self.tracks:
            track.predict(self.dt_scan)
        updated, free = set(), np.ones(len(pts), bool)             # free = not explained yet

        # a) points near the surface of a known ball belong to it (to the nearest one, if balls are close together)
        known = [t for t in self.tracks if t.is_ball and t.confirmed]
        gaps = np.array([np.abs(np.linalg.norm(pts - t.center, axis=1) - t.radius) for t in known]).reshape(len(known), len(pts))
        for k, track in enumerate(known):
            mine = np.flatnonzero((gaps[k] < 0.35) & (gaps[k] <= gaps.min(axis=0)))
            fit = None
            for tolerance in (0.2, 0.1, None):                     # fit, drop outliers (another obstacle?), fit again
                if len(mine) < self.min_points:
                    fit = None
                    break
                fit = fit_ball(pts[mine], p, self.lidar.range_std, track.radius, track.radius_std,
                               min_arc=np.radians(20), check=tolerance is None)
                if tolerance is not None:
                    mine = np.flatnonzero(free & (np.abs(np.linalg.norm(pts - fit[0], axis=1) - fit[1]) < tolerance))
            if fit is not None:
                self._update_ball(track, fit)
                updated.add(id(track))
                free[mine] = False
                track.classify(self._has_moved(pts[mine], scan))

        # b) group what is left, and try to explain each group
        for idx in self._clusters(pts, np.flatnonzero(free)):
            group = pts[idx]
            if len(idx) < self.min_points or np.ptp(group, axis=0).max() > 3.2:
                continue
            fit = fit_ball(group, p, self.lidar.range_std, 0.8, 0.5)
            violating = self._has_moved(group, scan)
            if fit is not None:
                center, radius, R_meas = fit[0], fit[1], fit[2][:d, :d] + 0.03**2 * np.eye(d)
            elif np.ptp(group, axis=0).max() < 2.5:
                center = 0.5 * (group.min(axis=0) + group.max(axis=0))
                radius, R_meas = np.linalg.norm(group - center, axis=1).max(), 0.1**2 * np.eye(d)
            else:
                continue
            candidates = [t for t in self.tracks if id(t) not in updated and np.linalg.norm(t.center - center) < 1.0
                          and t.is_ball == (fit is not None)]
            if candidates:
                if fit is None:                                    # shapeless: has to prove its motion until confirmed
                    candidates = [t for t in candidates if t.confirmed or violating]
                    if not candidates:
                        continue
                track = min(candidates, key=lambda t: np.linalg.norm(t.center - center))
                if fit is not None:
                    self._update_ball(track, fit)
                else:
                    track.update(center, R_meas)
                    track.radius = max(0.9 * track.radius, radius)
                track.classify(violating)
            elif fit is not None or violating:                     # a shapeless group is only tracked if it moves
                track = Track(center, radius, R_meas, is_ball=fit is not None)
                self.tracks.append(track)
            else:
                continue
            updated.add(id(track))
            free[idx] = False

        # c) forget tracks that are gone
        for track in self.tracks:
            if id(track) not in updated:
                track.misses += 3 if self._sees_through(scan, track) else 1       # occluded tracks live on for a while
        self.tracks = [t for t in self.tracks if t.misses <= (1 if not t.confirmed else 9 if t.is_ball else 3) and (t.is_ball or t.moving)]

        # d) the map remembers everything that does not move
        surfaces = [t for t in self.tracks if t.confirmed]
        on_moving = np.zeros(len(pts), bool)
        explained = np.zeros(len(pts), bool)
        for t in surfaces:
            gap = np.linalg.norm(pts - t.center, axis=1) - t.radius
            explained |= gap < 0.1
            if t.moving:
                on_moving |= gap < 0.3
        self.loose = pts[~explained]
        self.map.update(p, world_dirs, ranges, self.lidar.max_range, pts[~on_moving])
        self.map_points = self.map.points()
        for t in surfaces:                                         # hide what a moving ball left behind in the map
            if t.moving and len(self.map_points):
                self.map_points = self.map_points[np.linalg.norm(self.map_points - t.center, axis=1) > t.radius + 0.3]
        self.history.append(scan)

    def shift(self, delta):
        """The EKF just corrected the drone's position by `delta`. Where the obstacles are RELATIVE to the drone is known
        much better than where the drone is, so they move along. Otherwise every GPS fix would look like a jerk of all
        obstacles and spoil their velocities."""
        for track in self.tracks:
            track.s[:track.dim] += delta
        self.loose = self.loose + delta

    # ---- output: obstacles as sets, exactly like in Part 1 -------------------------------
    def balls(self, age):
        return [t.ball(age) for t in self.tracks if t.confirmed]

    def for_planner(self, age):
        cloud = [PointCloud(self.map_points)] if len(self.map_points) else []
        return self.balls(age) + cloud

    def for_safety(self, p, age, reach=4.0, spread=0.4, max_points=16):
        """Balls, plus the nearest loose points in every direction (each at least `spread` rad from the others):
        a corner or a corridor needs a constraint on every side, not only the very nearest point."""
        diff = self.loose - p
        dist = np.linalg.norm(diff, axis=1)
        order = np.argsort(dist)
        order = order[(dist[order] < reach) & (dist[order] > 1e-6)]
        chosen, dirs = [], diff / np.maximum(dist, 1e-9)[:, None]
        while len(order) and len(chosen) < max_points:
            chosen.append(order[0])
            order = order[dirs[order] @ dirs[order[0]] < np.cos(spread)]
        balls = self.balls(age)
        out = list(balls)
        for q in self.loose[chosen]:
            # a loose point next to a moving ball most likely belongs to it (imperfect fit): assume it moves along
            near = [(b.distance_to(Ball(q, 0.0)), b) for b in balls if b.moving]
            gap, ball = min(near, key=lambda g: g[0], default=(np.inf, None))
            out.append(Ball(q, 0.0, ball.velocity) if gap < 0.5 else Ball(q, 0.0))
        return out

    # ---- helpers -------------------------------------------------------------------------
    def _update_ball(self, track, fit):
        center, radius, cov = fit
        d = len(center)
        track.update(center, cov[:d, :d] + 0.03**2 * np.eye(d))    # + jitter of the drone's own position estimate
        track.radius, track.radius_std = radius, max(np.sqrt(cov[d, d]), 0.03)

    def _clusters(self, pts, idx):
        """Groups of points connected by gaps smaller than `cluster_dist`."""
        if len(idx) == 0:
            return []
        pairs = cKDTree(pts[idx]).query_pairs(self.cluster_dist, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx),) * 2)
        n, label = connected_components(graph, directed=False)
        return [idx[label == k] for k in range(n)]

    def _seen_range(self, scan, pts, tolerance=0.15):
        """(distance from the scan's origin to each point, how far that scan saw in that direction). Cautious: the
        shortest of all beams passing within `tolerance` metres of the point (at least 3), because at the edge of an
        obstacle a tiny position or heading error decides whether a beam hits or passes."""
        diff = pts - scan.origin
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
        angle, beams = self.beam_tree.query(diff / dist[:, None] @ scan.R, k=15)
        ranges = np.minimum(scan.ranges[beams], self.lidar.max_range)
        near = angle < tolerance / dist[:, None]
        near[:, :3] = True
        return dist, np.where(near, ranges, np.inf).min(axis=1)

    def _has_moved(self, pts, scan, margin=0.35, fraction=0.3):
        if len(self.history) < self.history.maxlen or len(pts) == 0:
            return False
        old = self.history[0]
        dist, seen = self._seen_range(old, pts)
        if np.mean(seen > dist + margin) > fraction:
            return True                                            # it is where nothing was
        if len(old.points) == 0:
            return False
        before = old.points[cKDTree(pts).query(old.points)[0] < 0.7]           # what was here half a second ago
        if len(before) < self.min_points:
            return False
        dist, seen = self._seen_range(scan, before)
        return bool(np.mean(seen > dist + margin) > 0.6)           # nothing is where it was

    def _sees_through(self, scan, track):
        dist, seen = self._seen_range(scan, track.center[None])
        return bool(seen[0] > dist[0] + track.radius)
