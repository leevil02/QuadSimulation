"""Set-based geometry. The drone and the obstacles are sets, not points.
Works in any dimension (2D now, 3D later) because everything uses numpy vectors.

Every obstacle shape offers the same small interface, so the planner, the safety filter and the
simulation never need to know which shape they are dealing with:

    signed_distance(points)   distance from point(s) to the set (negative inside). Vectorised.
    distance_info(p)          (distance, gradient n, Hessian H) of that distance function at ONE point.
                              The safety filter needs n and H (see avoidance.py).
    signature()               the numbers that define the set (used to detect changes)
    center                    a representative point (for logging)
    velocity, motion          how it moves (zero / None = static). `step(dt, rng)` advances it one time step
                              following its motion law (see motion.py).
    moving                    whether to treat it as moving (it has a motion law, or a nonzero estimated velocity)
    ray_distance(o, dirs)     distance from point o to the set along each unit direction, inf = miss (used by the lidar)
    with_signature(sig)       a static copy of the same kind of shape with the given signature (for replaying
                              a recorded run)
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Ball:
    """All points within `radius` of `center` (disc in 2D, sphere in 3D)."""
    center: np.ndarray
    radius: float
    velocity: np.ndarray = None      # known exactly in the ideal simulation; zeros = static
    motion: object = None            # a motion law from motion.py, or None

    def __post_init__(self):
        self.center = np.asarray(self.center, float)
        self.velocity = np.zeros_like(self.center) if self.velocity is None else np.asarray(self.velocity, float)

    @property
    def half_extent(self):
        return np.full_like(self.center, self.radius)

    def translate(self, delta):
        self.center = self.center + delta

    def step(self, dt, rng):
        if self.motion is not None:
            self.motion.step(self, dt, rng)

    def with_signature(self, sig):
        return Ball(np.asarray(sig[:-1], float), float(sig[-1]))

    def signed_distance(self, points):
        return np.linalg.norm(np.asarray(points) - self.center, axis=-1) - self.radius

    def distance_to(self, other) -> float:
        """Gap between this ball and another set (a Ball or a Rectangle). Negative = overlap."""
        return float(other.signed_distance(self.center) - self.radius)

    def contains(self, point) -> bool:
        return bool(np.linalg.norm(point - self.center) <= self.radius)

    def distance_info(self, p):
        diff = p - self.center
        d = np.linalg.norm(diff)
        n = diff / d
        return d - self.radius, n, (np.eye(len(p)) - np.outer(n, n)) / d    # curved: H = (I - n n') / d

    def ray_distance(self, origin, directions):
        to_center = self.center - origin
        along = directions @ to_center                             # closest approach of each ray to the center
        half_chord_sq = self.radius**2 - (to_center @ to_center - along**2)
        with np.errstate(invalid="ignore"):
            r = along - np.sqrt(half_chord_sq)
        return np.where((half_chord_sq >= 0) & (r >= 0), r, np.inf)

    @property
    def moving(self):
        return self.motion is not None or bool(np.any(self.velocity))

    def signature(self):
        return np.concatenate([self.center, [self.radius]])


@dataclass
class Rectangle:
    """Axis-aligned rectangle (a box in 3D): every point between the corners `low` and `high`."""
    low: np.ndarray
    high: np.ndarray
    velocity: np.ndarray = None      # known exactly in the ideal simulation; zeros = static
    motion: object = None            # a motion law from motion.py, or None

    def __post_init__(self):
        self.low, self.high = np.asarray(self.low, float), np.asarray(self.high, float)
        self.velocity = np.zeros_like(self.low) if self.velocity is None else np.asarray(self.velocity, float)

    @property
    def half_extent(self):
        return 0.5 * (self.high - self.low)

    def translate(self, delta):
        self.low, self.high = self.low + delta, self.high + delta

    def step(self, dt, rng):
        if self.motion is not None:
            self.motion.step(self, dt, rng)

    def with_signature(self, sig):
        d = len(sig) // 2
        return Rectangle(np.asarray(sig[:d], float), np.asarray(sig[d:], float))

    @classmethod
    def from_center(cls, center, size, velocity=None, motion=None):
        """Rectangle with the given center and full side lengths, e.g. size = (width, height)."""
        center, half = np.asarray(center, float), 0.5 * np.asarray(size, float)
        return cls(center - half, center + half, velocity, motion)

    @property
    def center(self):
        return 0.5 * (self.low + self.high)

    def signed_distance(self, points):
        q = np.asarray(points, float)
        outside = np.maximum(self.low - q, q - self.high)          # per axis: how far outside (negative = inside)
        return np.linalg.norm(np.maximum(outside, 0.0), axis=-1) + np.minimum(np.max(outside, axis=-1), 0.0)

    def contains(self, point) -> bool:
        return bool(np.all(point >= self.low) and np.all(point <= self.high))

    def distance_info(self, p):
        outside = np.maximum(self.low - p, p - self.high)
        clamped = outside > 0                                      # axes along which p is beyond the rectangle
        if clamped.any():
            diff = p - np.clip(p, self.low, self.high)             # vector from the closest point to p
            d = np.linalg.norm(diff)
            n = diff / d
            # Flat face (one clamped axis): H = 0. Corner/edge: the distance behaves like the distance to
            # a point in the clamped directions, H = (P - n n') / d with P projecting onto those axes.
            return d, n, (np.diag(clamped.astype(float)) - np.outer(n, n)) / d
        i = int(np.argmax(outside))                                # inside: leave through the nearest face
        n = np.zeros(len(p))
        n[i] = 1.0 if p[i] - self.high[i] >= self.low[i] - p[i] else -1.0
        return float(outside[i]), n, np.zeros((len(p), len(p)))

    def ray_distance(self, origin, directions):
        with np.errstate(divide="ignore", invalid="ignore"):       # slab method; a ray parallel to a face divides by 0
            t1, t2 = (self.low - origin) / directions, (self.high - origin) / directions
        enter = np.nanmax(np.minimum(t1, t2), axis=1)
        leave = np.nanmin(np.maximum(t1, t2), axis=1)
        return np.where((enter <= leave) & (enter >= 0), enter, np.inf)

    @property
    def moving(self):
        return self.motion is not None or bool(np.any(self.velocity))

    def signature(self):
        return np.concatenate([self.low, self.high])


class PointCloud:
    """A static set of points, e.g. everything the lidar has mapped so far. Says nothing about what is behind them."""
    motion, moving = None, False

    def __init__(self, points):
        self.points = np.asarray(points, float)
        self.velocity = np.zeros(self.points.shape[1])
        self._tree = cKDTree(self.points)

    @property
    def center(self):
        return self.points.mean(axis=0)

    def signed_distance(self, points):
        return self._tree.query(np.asarray(points, float))[0]

    def distance_info(self, p):
        return Ball(self.points[self._tree.query(p)[1]], 0.0).distance_info(p)     # the nearest point

    def signature(self):
        return self.points.ravel()
