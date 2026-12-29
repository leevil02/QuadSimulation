"""SENSORS: the only thing the drone gets to see of the world in Part 2.

Each sensor takes the TRUE state (which only the simulation knows) and returns a noisy measurement.

  Gps     position and velocity in the world frame, slow (5 Hz), white noise.
  Imu     acceleration and yaw rate in the BODY frame, every time step, white noise + slowly drifting bias.
          Like every accelerometer it feels all forces except gravity ("specific force"): at rest it reads +g upwards.
          The double integrator has no gravity, so there it simply reads the acceleration.
  Lidar   range along a fixed set of body-frame beams (10 Hz), range noise, limited range, dropouts.

Works in 2D and 3D. Attitudes are rotation matrices R (body to world).
"""
import numpy as np


def rotation(yaw, dim):
    """Body-to-world rotation by `yaw` (acts on x, y; z is unaffected in 3D)."""
    R, c, s = np.eye(dim), np.cos(yaw), np.sin(yaw)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def exp_rotation(phi, dim):
    """Rotation matrix for a rotation vector `phi` (1 number: an angle in the x-y plane of the axes; 3: axis * angle)."""
    if len(phi) == 1:
        return rotation(phi[0], dim)
    angle = np.linalg.norm(phi)
    K = cross_matrix(phi)
    if angle < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + np.sin(angle) / angle * K + (1 - np.cos(angle)) / angle**2 * K @ K


def log_rotation(R, n):
    """Inverse of exp_rotation: the rotation vector with n = 1 or 3 numbers."""
    if n == 1:
        return np.array([np.arctan2(R[1, 0], R[0, 0])])
    angle = np.arccos(np.clip(0.5 * (np.trace(R) - 1), -1, 1))
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w if angle < 1e-8 else w * angle / np.sin(angle)


def cross_matrix(a):
    """[a]x, so that [a]x b = a x b."""
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


class Gps:
    def __init__(self, pos_std=0.3, vel_std=0.1):
        self.pos_std, self.vel_std = pos_std, vel_std

    def measure(self, p, v, rng):
        """Return [position, velocity]."""
        return np.concatenate([p + self.pos_std * rng.normal(size=len(p)), v + self.vel_std * rng.normal(size=len(v))])


class Imu:
    """Noise is per sample. The biases start at a random value and then do a slow random walk."""

    def __init__(self, dim, dt, rng, accel_std=0.1, gyro_std=0.01, accel_bias_std=0.1, gyro_bias_std=0.01,
                 accel_bias_walk=0.005, gyro_bias_walk=0.0005, n_gyro=1):
        self.dt, self.accel_std, self.gyro_std = dt, accel_std, gyro_std
        self.accel_bias_walk, self.gyro_bias_walk = accel_bias_walk, gyro_bias_walk     # per sqrt-second
        self.accel_bias = accel_bias_std * rng.normal(size=dim)
        self.gyro_bias = gyro_bias_std * rng.normal(size=n_gyro)

    def measure(self, force, R, omega, rng):
        """`force`: true specific force (acceleration minus gravity) in the world frame, `omega`: true body rates.
        Return (body-frame specific force, body rates) with noise and bias."""
        d, n = len(force), len(omega)
        self.accel_bias = self.accel_bias + self.accel_bias_walk * np.sqrt(self.dt) * rng.normal(size=d)
        self.gyro_bias = self.gyro_bias + self.gyro_bias_walk * np.sqrt(self.dt) * rng.normal(size=n)
        accel = R.T @ force + self.accel_bias + self.accel_std * rng.normal(size=d)
        return accel, omega + self.gyro_bias + self.gyro_std * rng.normal(size=n)


class Lidar:
    """`directions` are unit vectors in the body frame: a full circle in 2D, a full sphere in 3D.
    A beam that hits nothing within `max_range` (or drops out) returns inf; the drone cannot tell which."""

    def __init__(self, dim, n_beams=None, max_range=8.0, range_std=0.03, dropout=0.02):
        self.max_range, self.range_std, self.dropout = max_range, range_std, dropout
        if dim == 2:
            angle = np.arange(n_beams or 360) * 2 * np.pi / (n_beams or 360)
            self.directions = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        else:                                                  # Fibonacci sphere: evenly spread directions
            n = n_beams or 3000
            z = 1 - 2 * (np.arange(n) + 0.5) / n
            angle = np.arange(n) * np.pi * (3 - np.sqrt(5))
            r = np.sqrt(1 - z**2)
            self.directions = np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)

    def measure(self, p, R, obstacles, rng):
        """Return one range per beam."""
        world = self.directions @ R.T
        r = np.min([o.ray_distance(p, world) for o in obstacles], axis=0) if obstacles else np.full(len(world), np.inf)
        noisy = np.maximum(r + self.range_std * rng.normal(size=len(r)), 0.0)
        noisy[(r > self.max_range) | (rng.random(len(r)) < self.dropout)] = np.inf
        return noisy
