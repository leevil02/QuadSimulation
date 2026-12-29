"""One place that defines the scenario, so every script stays in sync."""
import copy
import os
from dataclasses import dataclass
import numpy as np
from models import DoubleIntegrator
from planning import StraightLinePlanner, RRTPlanner, AStarPlanner
from control import LQRController, MPCController, PIDController
from avoidance import PassThrough, CbfQpFilter
from sets import Ball, Rectangle
from vehicle import GRAVITY, PointMassVehicle, QuadrotorVehicle
from motion import Linear, RandomWalk
from navigation import PerfectNavigation, SensorNavigation
from sensors import Gps, Lidar
import simulation

DIM = int(os.environ.get("DRONE_DIM", 2))   # 2 or 3; the environment variable lets a script pick without editing this file (most plots are 2D only; animate_3d.py needs 3)
SCENE = "crossing"             # static 2D: "two_balls", "centered_ball", "cup", "wall"; moving 2D: "crossing", "random_balls", "mixed"
                                # static 3D: "two_balls", "centered_ball", "wall", "window"; moving 3D: "crossing", "random_balls"
PLANNER = "rrt"                 # "rrt" (RRT*), "astar" (A* on a grid) or "straight" (straight line, CBF does the avoiding)
CONTROLLER = "lqr"              # or "mpc" or "pid"
MODEL = "quadrotor"             # what flies: "quadrotor" (tilts to accelerate; 2D: planar, x-z plane) or "double_integrator" (Part 1)
SAFETY = "cbf"                  # or "none" (no safety filter)
SENSING = "noisy"               # "noisy" (Part 2: GPS + IMU + lidar, EKF, perception) or "ideal" (Part 1: everything known exactly)
DT = 0.02
DRONE_RADIUS = 0.3
SAFETY_MARGIN = 0.1             # extra clearance the CBF keeps [m]
GRID_RES = 0.2 if DIM == 2 else 0.4   # A* grid cell size [m] (coarser in 3D: the grid grows fast)
PLAN_MARGIN = 0.3               # extra clearance RRT keeps from obstacles (> SAFETY_MARGIN, so the CBF stays idle)
V_MAX = 2.0                     # planner speed limit [m/s]
OBSTACLE_ACCEL = 3.0            # CBF: assumed worst-case acceleration of moving obstacles [m/s^2] (see avoidance.py).
                                # The CBF then keeps >= OBSTACLE_ACCEL / (k1 k2) = 0.75 m extra from moving obstacles, about
                                # the braking distance after a random walker (max 1.2 m/s) reverses: (2 x 1.2)^2 / (2 x 4) = 0.72 m

# --- sensors (used when SENSING = "noisy") ---
GPS_POS_STD, GPS_VEL_STD, GPS_PERIOD = 0.3, 0.1, 0.2            # [m], [m/s], [s]
IMU = dict(accel_std=0.1, gyro_std=0.01,                        # noise per sample, every DT [m/s^2], [rad/s]
           accel_bias_std=0.1, gyro_bias_std=0.01,              # initial (unknown) biases
           accel_bias_walk=0.005, gyro_bias_walk=0.0005)        # how fast they drift [per sqrt(s)]
IMU_SUBSTEPS = 5                                                # quadrotor: inner loop and IMU run this much faster than DT (250 Hz)
LIDAR_RANGE, LIDAR_STD, LIDAR_DROPOUT, LIDAR_PERIOD = 8.0, 0.03, 0.02, 0.1    # [m], [m], fraction of beams lost, [s]
LIDAR_BEAMS = 360 if DIM == 2 else 3000                         # circle / sphere
COMPASS_STD = np.radians(2)                                     # error of the initial heading [rad]

A_MAX = 4.0                     # acceleration limit [m/s^2]
GOAL_TOL = 0.1                  # terminate when distance to goal < this [m]


@dataclass
class Scene:
    start: np.ndarray
    goal: np.ndarray
    obstacles: list             # list of sets.Ball / sets.Rectangle (some may move: obstacle.motion)
    bounds: tuple               # (low, high) corners of the region RRT samples from / plots show

    @property
    def moving(self):
        return any(o.motion is not None for o in self.obstacles)


def _wall():
    """One long wall across the straight line; the way around is at either end."""
    return [Rectangle(np.array([4.2, -2.3]), np.array([5.8, 12.8]))]


def _cup():
    """U-shaped trap that opens towards the start: a back wall and two arms (three rectangles)."""
    return [Rectangle.from_center([5.0, 0.0], [1.4, 7.4]),       # back wall
            Rectangle.from_center([2.8, 3.0], [3.0, 1.4]),       # top arm
            Rectangle.from_center([2.8, -3.0], [3.0, 1.4])]      # bottom arm


def _wandering_balls(dim):
    """Four balls doing a random walk in a box between start and goal (2D or 3D)."""
    lo, hi = np.array([2.0, -4.0, -3.0][:dim]), np.array([8.5, 4.0, 3.0][:dim])
    motion = lambda: RandomWalk(accel_std=0.8, max_speed=1.2, bounds=(lo, hi))
    spec = [([4.0, 1.5, 0.5], 0.7, [0.3, -0.4, 0.2]), ([5.5, -1.5, -0.5], 0.6, [-0.2, 0.4, 0.1]),
            ([7.0, 1.0, 0.8], 0.8, [0.3, 0.3, -0.2]), ([3.0, -2.0, -0.8], 0.5, [0.4, 0.2, 0.1])]
    return [Ball(p[:dim], r, velocity=v[:dim], motion=motion()) for p, r, v in spec]


if DIM == 2:
    SCENES = {
        # the straight start->goal line is y = 0.6 x; both balls sit slightly off-centre on it
        "two_balls": Scene(np.array([0.0, 0.0]), np.array([10.0, 6.0]),
                           [Ball(np.array([4.0, 2.8]), 0.9), Ball(np.array([7.5, 3.8]), 0.8)],
                           ((-1.0, -3.0), (12.0, 9.0))),
        # situations where a purely local method (straight line + CBF) gets stuck
        "centered_ball": Scene(np.array([0.0, 0.0]), np.array([10.0, 0.0]),
                               [Ball(np.array([5.0, 0.0]), 1.0)], ((-1.0, -4.0), (12.0, 4.0))),
        "cup": Scene(np.array([0.0, 0.5]), np.array([10.0, 0.5]), _cup(), ((-1.0, -6.0), (12.0, 6.0))),
        "wall": Scene(np.array([0.0, 0.0]), np.array([10.0, 0.0]), _wall(), ((-1.0, -5.0), (12.0, 15.0))),
        # MOVING obstacles (the drone is told their exact positions and velocities, but not what they do next)
        # a ball patrolling across the straight line
        "crossing": Scene(np.array([0.0, 0.0]), np.array([10.0, 0.0]),
                          [Ball([5.0, -2.5], 0.8, velocity=[0.0, 1.6], motion=Linear(bounds=((4.0, -4.0), (6.0, 4.0))))],
                          ((-1.0, -5.0), (12.0, 5.0))),
        # four balls wandering randomly in the middle of the field
        "random_balls": Scene(np.array([0.0, 0.0]), np.array([10.0, 0.0]), _wandering_balls(2),
                              ((-1.0, -5.0), (12.0, 5.0))),
        # a patrolling ball, a small square coming straight at the drone, and a static ball
        "mixed": Scene(np.array([0.0, 0.0]), np.array([10.0, 0.5]),
                       [Ball([3.5, -2.0], 0.7, velocity=[0.0, 1.2], motion=Linear(bounds=((3.0, -3.5), (4.0, 3.5)))),
                        Rectangle.from_center([8.5, 0.3], [1.0, 1.0], velocity=[-0.9, 0.0],
                                              motion=Linear(bounds=((5.0, -1.5), (9.5, 1.5)))),
                        Ball([6.5, -2.0], 0.8)],
                       ((-1.0, -5.0), (12.0, 5.0))),
    }
else:
    def _window_wall():
        """A wall (x = 4.2..5.8) spanning y, z in [-3, 5] with a 3 x 3 m window at y, z in [0.5, 3.5]:
        four boxes around the hole. The only short way through is the window."""
        x0, x1, lo, hi, w0, w1 = 4.2, 5.8, -3.0, 5.0, 0.5, 3.5
        return [Rectangle(np.array([x0, lo, lo]), np.array([x1, w0, hi])),      # beside the window (y < w0)
                Rectangle(np.array([x0, w1, lo]), np.array([x1, hi, hi])),      # beside the window (y > w1)
                Rectangle(np.array([x0, w0, lo]), np.array([x1, w1, w0])),      # below the window
                Rectangle(np.array([x0, w0, w1]), np.array([x1, w1, hi]))]      # above the window

    SCENES = {
        "two_balls": Scene(np.zeros(3), np.array([10.0, 6.0, 4.0]),
                           [Ball(np.array([4.0, 2.8, 1.9]), 0.9), Ball(np.array([7.5, 3.8, 3.3]), 0.8)],
                           ((-1.0, -3.0, -2.0), (12.0, 9.0, 7.0))),
        "centered_ball": Scene(np.zeros(3), np.array([10.0, 0.0, 0.0]),
                               [Ball(np.array([5.0, 0.0, 0.0]), 1.0)], ((-1.0, -4.0, -4.0), (12.0, 4.0, 4.0))),
        "wall": Scene(np.zeros(3), np.array([10.0, 0.0, 0.0]),
                      [Rectangle(np.array([4.2, -2.5, -2.5]), np.array([5.8, 2.5, 2.5]))],
                      ((-1.0, -5.0, -5.0), (12.0, 5.0, 5.0))),
        "window": Scene(np.zeros(3), np.array([10.0, 0.0, 0.0]), _window_wall(),
                        ((-1.0, -3.0, -3.0), (12.0, 7.0, 7.0))),
        # MOVING obstacles
        "crossing": Scene(np.zeros(3), np.array([10.0, 0.0, 0.0]),
                          [Ball([5.0, -2.5, 0.3], 0.8, velocity=[0.0, 1.6, 0.0],
                                motion=Linear(bounds=((4.0, -4.0, -4.0), (6.0, 4.0, 4.0))))],
                          ((-1.0, -5.0, -4.0), (12.0, 5.0, 4.0))),
        "random_balls": Scene(np.zeros(3), np.array([10.0, 0.0, 0.0]), _wandering_balls(3),
                              ((-1.0, -5.0, -4.0), (12.0, 5.0, 4.0))),
    }

# the selected scene, also exposed as module-level names for main.py / animate.py
START, GOAL = SCENES[SCENE].start, SCENES[SCENE].goal
OBSTACLES, BOUNDS = SCENES[SCENE].obstacles, SCENES[SCENE].bounds


def run_scenario(controller_name=CONTROLLER, safety_name=SAFETY, a_max=A_MAX, goal_speed_tol=None,
                 obstacles=None, planner_name=PLANNER, scene_name=SCENE, seed=0, obstacle_accel=None,
                 sensing=None, max_time=60.0, model_name=None):
    model_name = MODEL if model_name is None else model_name
    sensing = SENSING if sensing is None else sensing
    scene = SCENES[scene_name]
    # obstacles may move during a run, so every run gets its own copy and the scene keeps its start state
    obstacles = copy.deepcopy(scene.obstacles) if obstacles is None else obstacles
    model = DoubleIntegrator(dim=DIM, dt=DT, a_max=a_max)          # what the outer loop is designed with, whatever flies
    quadrotor = model_name == "quadrotor"

    if sensing == "ideal":
        navigation, replan = PerfectNavigation(), "on_change"
    else:
        # faster sampling of the same IMU: more noise per sample, the same noise after averaging
        faster = np.sqrt(IMU_SUBSTEPS) if quadrotor else 1.0
        imu = {**IMU, "accel_std": IMU["accel_std"] * faster, "gyro_std": IMU["gyro_std"] * faster}
        navigation = SensorNavigation(DIM, DT, scene.bounds, seed, Gps(GPS_POS_STD, GPS_VEL_STD),
                                      Lidar(DIM, LIDAR_BEAMS, LIDAR_RANGE, LIDAR_STD, LIDAR_DROPOUT), imu,
                                      GPS_PERIOD, LIDAR_PERIOD, COMPASS_STD, gravity=GRAVITY if quadrotor else 0.0,
                                      imu_dt=DT / IMU_SUBSTEPS if quadrotor else DT)
        replan = "if_blocked"

    clearance = DRONE_RADIUS + PLAN_MARGIN
    if planner_name == "rrt":
        planner = RRTPlanner(scene.bounds, clearance=clearance, v_max=V_MAX, dt=DT, replan=replan)
    elif planner_name == "astar":
        planner = AStarPlanner(scene.bounds, clearance=clearance, v_max=V_MAX, dt=DT, resolution=GRID_RES, replan=replan)
    else:
        planner = StraightLinePlanner(v_max=V_MAX)
    controller = {"mpc": MPCController, "lqr": LQRController, "pid": PIDController}[controller_name](model, a_max=a_max)
    safety = (CbfQpFilter(model, DRONE_RADIUS, SAFETY_MARGIN, a_max=a_max,
                         obstacle_accel=OBSTACLE_ACCEL if obstacle_accel is None else obstacle_accel)
              if safety_name == "cbf" else PassThrough())

    x0 = np.concatenate([scene.start, np.zeros(DIM)])
    vehicle = (QuadrotorVehicle(DIM, DT, x0, IMU_SUBSTEPS) if quadrotor
               else PointMassVehicle(model, x0, navigation.yaw_model(), seed))
    hist = simulation.run(model, vehicle, planner, controller, safety, scene.goal, obstacles,
                          DRONE_RADIUS, GOAL_TOL, goal_speed_tol, max_time, seed, navigation)
    hist.plan_count = getattr(planner, "plan_count", 0)      # how many times the planner (re)planned
    hist.plan_info = getattr(planner, "info", None)      # search data (RRT tree / A* cells) and path, for plotting
    return model, hist
