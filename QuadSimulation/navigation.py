"""NAVIGATION: everything between the world and the planner/controller/safety filter. The simulation hands the TRUE world
to `observe`; what comes out as `belief()` is all the drone's decisions may be based on. In between, the vehicle feeds the IMU (`imu`)
and its inner loop asks for the newest `attitude()`, much more often than the outer loop runs.

  PerfectNavigation   Part 1: the belief IS the truth.
  SensorNavigation    Part 2: truth -> noisy sensors -> EKF + lidar perception -> belief.
"""
from dataclasses import dataclass
import numpy as np
from estimation import Ekf, QuadrotorEkf
from models import YawDrift
from perception import Perception
from sensors import Gps, Imu, Lidar, exp_rotation


@dataclass
class Belief:
    x: np.ndarray                   # [position, velocity]
    R: np.ndarray                   # attitude, body to world
    planner_obstacles: list
    safety_obstacles: list
    pos_uncertainty: float = 0.0    # bounds handed to the safety filter
    vel_uncertainty: float = 0.0


class PerfectNavigation:
    def start(self, vehicle, obstacles):
        self.vehicle = vehicle
        self.x, self.R, self.obstacles = vehicle.x, vehicle.R, obstacles

    def imu(self, force, R, omega):
        pass                        # no need to measure anything

    def observe(self, k, x, R, obstacles):
        self.x, self.R, self.obstacles = x, R, obstacles

    def attitude(self):
        return self.vehicle.R, self.vehicle.omega

    def belief(self):
        return Belief(self.x, self.R, self.obstacles, self.obstacles)

    def record(self):
        return None

    def yaw_model(self):
        return YawDrift(0.0, 0.0)   # the heading plays no role in the ideal world


class SensorNavigation:
    """`gravity` = 0: point mass with a wandering heading (Ekf). Otherwise a quadrotor (QuadrotorEkf).
    `imu_dt`: time between IMU samples."""

    def __init__(self, dim, dt, bounds, seed=0, gps=None, lidar=None, imu_params=None, gps_period=0.2, lidar_period=0.1,
                 compass_std=np.radians(2), level_std=np.radians(0.5), n_sigma=2.0, gravity=0.0, imu_dt=None):
        self.rng = np.random.default_rng([seed, 2])                # separate from the obstacles' randomness
        self.dim, self.dt, self.n_sigma, self.gravity = dim, dt, n_sigma, gravity
        self.compass_std, self.level_std, self.imu_dt = compass_std, level_std, imu_dt or dt
        self.n_att = 3 if gravity and dim == 3 else 1
        self.gps, self.lidar = gps or Gps(), lidar or Lidar(dim)
        self.sensor = Imu(dim, self.imu_dt, self.rng, n_gyro=self.n_att, **(imu_params or {}))
        self.gps_every, self.lidar_every = round(gps_period / dt), round(lidar_period / dt)
        self.perception = Perception(self.lidar, bounds, lidar_period, map_res=0.2 if dim == 2 else 0.3,
                                     cluster_dist=0.3 if dim == 2 else 0.6)
        self.since_scan = 0.0

    def yaw_model(self):
        return YawDrift(self.rng.uniform(-np.pi, np.pi))

    def start(self, vehicle, obstacles):
        """Two seconds of calibration at rest before take-off (the clock and the obstacles start afterwards)."""
        d, R, p, v = self.dim, vehicle.R, vehicle.x[:self.dim], vehicle.x[self.dim:]
        n_imu = round(2.0 / self.imu_dt)
        n_fixes = round(2.0 / self.dt) // self.gps_every
        fixes = [self.gps.measure(p, v, self.rng) for _ in range(n_fixes)]
        at_rest = self.gravity * np.eye(d)[-1]
        samples = [self.sensor.measure(at_rest, R, np.zeros(self.n_att), self.rng) for _ in range(n_imu)]
        means = (np.mean(fixes, axis=0), np.mean([s[0] for s in samples], axis=0), np.mean([s[1] for s in samples], axis=0))
        if self.gravity:                                           # it stands (almost) level; a compass gives the yaw
            std = np.array([self.level_std] if d == 2 else [self.level_std, self.level_std, self.compass_std])
            R0 = R @ exp_rotation(std * self.rng.normal(size=self.n_att), d)
            self.ekf = QuadrotorEkf(d, self.imu_dt, self.gps, self.sensor, *means, R0, std, n_fixes, n_imu, self.gravity)
        else:
            yaw = np.arctan2(R[1, 0], R[0, 0]) + self.compass_std * self.rng.normal()
            self.ekf = Ekf(d, self.imu_dt, self.gps, self.sensor, *means, yaw, self.compass_std, n_fixes, n_imu)
        self.omega = np.zeros(self.n_att)
        self.fix = fixes[-1]
        self._scan(p, R, obstacles)

    def imu(self, force, R, omega):
        """One IMU sample: true specific force (world frame), attitude and body rates during the last `imu_dt`."""
        accel, gyro = self.sensor.measure(force, R, omega, self.rng)
        self.ekf.predict(accel, gyro)
        self.omega = gyro - self.ekf.gyro_bias

    def attitude(self):
        return self.ekf.attitude, self.omega

    def observe(self, k, x, R, obstacles):
        """Called after time step k with the new true state: GPS and lidar, when they are due."""
        d = self.dim
        if k % self.gps_every == 0:
            self.fix = self.gps.measure(x[:d], x[d:], self.rng)
            before = self.ekf.x[:d]
            self.ekf.update_gps(self.fix)
            self.perception.shift(self.ekf.x[:d] - before)
        self.since_scan += self.dt
        if k % self.lidar_every == 0:
            self._scan(x[:d], R, obstacles)

    def _scan(self, p, R, obstacles):
        ranges = self.lidar.measure(p, R, obstacles, self.rng)
        self.perception.update(self.ekf.x[:self.dim], self.ekf.attitude, ranges)
        self.since_scan = 0.0

    def belief(self):
        x = self.ekf.x
        # The obstacles were measured from the drone, so an error of its absolute position shifts drone and obstacles
        # alike and cancels: only the lidar's own noise is left in the gap. The velocity error does not cancel.
        return Belief(x, self.ekf.attitude, self.perception.for_planner(self.since_scan),
                      self.perception.for_safety(x[:self.dim], self.since_scan),
                      self.n_sigma * self.lidar.range_std, self.n_sigma * self.ekf.std(self.ekf.v))

    def record(self):
        """Snapshot for plots and statistics."""
        return {"s": self.ekf.s.copy(), "R": self.ekf.attitude.copy(), "P": self.ekf.P.copy(), "gps": self.fix, "scan": self.perception.points,
                "map": self.perception.map_points, "balls": self.perception.balls(self.since_scan)}
