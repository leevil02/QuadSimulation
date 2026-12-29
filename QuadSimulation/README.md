# Part 2: noisy sensors

Part 1 flew a 2D double-integrator drone that knew its own state and every obstacle EXACTLY. Here it knows neither: it has
a noisy GPS, IMU and lidar, estimates its state with an EKF, and finds the obstacles in the lidar scans.
What flies is a quadrotor that has to tilt to accelerate. Planner, controller and safety filter are the ones from Part 1.

Two switches in `scenario.py` lead from ideal to realistic, so the effect of each step can be measured:

| `MODEL` | `SENSING` | |
|---|---|---|
| `double_integrator` | `ideal` | Part 1 (identical trajectories) |
| `quadrotor` | `ideal` | realistic drone, everything known exactly |
| `quadrotor` | `noisy` | realistic drone and sensors (default) |

(`double_integrator` + `noisy` works too.) The [report](../report.pdf) follows the same steps; all its figures and
numbers come from `python report_results.py`.

## Pipeline (see `simulation.py`)

                 ┌──────────── belief: state, obstacles, uncertainty ────────────┐
                 ▼                          ▼                                    ▼
              planner ─► controller (LQR or MPC) ─► CBF-QP safety filter ─► drone + world (the truth)
                                                                                 │
        EKF ◄── GPS (5 Hz), IMU (50 Hz) ◄────────────────────────────────────────┤
         └─► perception: tracked balls + map ◄── lidar (10 Hz) ◄─────────────────┘

The truth only enters `navigation.observe`; decisions only use `navigation.belief()`.

**Quadrotor** (`vehicle.py`). In 2D a planar quadrotor in the vertical x-z plane (two rotors, one tilt angle), in 3D four
rotors and a full attitude. Gravity, air drag (unknown to the controllers), rotor lag and thrust limits. The Part 1
controllers are the outer loop (50 Hz) and still output an acceleration; an inner loop (250 Hz) turns it into tilt and
rotor thrusts. The achieved acceleration lags the command by about 0.2 s.

**Sensors** (`sensors.py`, parameters in `scenario.py`). GPS: 0.3 m and 0.1 m/s noise. IMU: noise plus unknown, drifting
biases, in the BODY frame. Lidar: 360 beams (3D: 3000), 8 m, 3 cm noise, 2 % of beams lost, also in the body frame.
The quadrotor's accelerometer feels thrust and drag but not gravity, as a real one. (The double integrator has no attitude;
with sensors it gets a heading that wanders slowly, and the commanded acceleration is applied in the body frame.)

**EKF** (`estimation.py`). State: position, velocity, attitude, accelerometer bias, gyro bias. The IMU drives the
prediction, GPS corrects it. The attitude makes the prediction nonlinear; without it a plain Kalman filter would do.
It starts from 2 s of averaging at rest on a surface level to 0.5 degrees, in 3D with a compass heading (2 degree error).
`QuadrotorEkf` estimates the full attitude as an error state, `Ekf` (double integrator) only the heading.

**Perception** (`perception.py`). Points a ball fits become a tracked ball with a Kalman-filtered velocity; other compact
groups are tracked (as an enclosing ball) only if they are seen to move; everything else goes into an occupancy map.
The planner gets balls + map. The safety filter gets balls + the nearest raw points of the newest scan.

**Uncertainty in the safety filter.** The EKF's position error is NOT added to the margin: obstacles are measured from the
drone, so that error shifts both alike and cancels. What is added is 2 sigma of the lidar noise, 2 sigma of each ball's
position, and 2 sigma of the estimated velocity (through the h_dot term of the CBF).

**Replanning.** The map changes with every scan, so the planners replan when the remaining path gets blocked or the
straight line to the goal becomes free, not on every change.

## Files

| file | role |
|---|---|
| `sets.py` | `Ball`, `Rectangle` (axis-aligned; a box in 3D) and `PointCloud` (the lidar map). Every obstacle shape offers `signed_distance`, `distance_info`, `signature`, `ray_distance` (for the lidar), and can move (`velocity`, `motion`, `step`) |
| `motion.py` | motion laws for moving obstacles: `Linear` (constant velocity / patrol, bouncing off a box) and `RandomWalk` (random acceleration, speed cap) |
| `vehicle.py` | what flies: `QuadrotorVehicle` (with its inner loop) or `PointMassVehicle` |
| `report_results.py` | all figures and numbers of the report (a few minutes) |
| `sensors.py` | `Gps`, `Imu`, `Lidar`: truth in, noisy measurement out |
| `estimation.py` | `Ekf`, `QuadrotorEkf`: IMU + GPS -> state and covariance |
| `perception.py` | ball fitting, `Track`, `OccupancyMap`, `Perception`: scans -> obstacles |
| `navigation.py` | `SensorNavigation` (Part 2) and `PerfectNavigation` (Part 1), interchangeable |
| `compare_sensing.py` | ideal vs noisy on every scene, with estimation errors (about half a minute) |
| `models.py` | `YawDrift` (the wandering heading) and the double integrator; the minimal interface a future model must provide |
| `planning.py` | `StraightLinePlanner`, and two global planners sharing a `PathPlanner` base (smoothing, path following, replanning): `RRTPlanner` (RRT*, or plain RRT with `rewire=False`) and `AStarPlanner` (A* on an occupancy grid) |
| `control.py` | `PIDController`, `LQRController` (Riccati) and `MPCController` |
| `avoidance.py` | `CbfQpFilter` (high-order CBF, solved as a small QP; uses the obstacle's relative velocity, plus an allowance `obstacle_accel` for obstacles that suddenly change velocity) and `PassThrough` |
| `simulation.py` | the closed loop |
| `scenario.py` | all parameters in one place: `SENSING` (`noisy`, `ideal`), sensor noise, `DIM` (2/3), `SCENE`, `PLANNER` (`rrt`, `astar`, `straight`), `CONTROLLER`, `SAFETY` |
| `plotting.py` | `obstacle_patch` (2D, any shape, optionally inflated), `draw_obstacle_3d` (sphere / box) and `draw_search` (RRT tree or A* cells, plus the path) |
| `main.py` | safety filter off vs on |
| `compare_planners.py` | straight line + CBF vs RRT* + CBF vs A* + CBF on every STATIC scene |
| `compare_moving.py` | the same comparison on the MOVING scenes, over several seeds, with and without the CBF allowance / filter (slow: RRT* replans a lot) |
| `compare_controllers.py` | PID vs LQR vs MPC |
| `animate.py` | GIF (2D): the truth (faint) and what the drone believes: scan, map, tracked balls, EKF estimate. Ideal world: planner search and CBF boundary |
| `animate_3d.py` | GIF (3D, needs `DIM = 3`). `CAMERA = "orbit"`: overview with a gently swinging camera. `CAMERA = "chase"`: third-person camera behind the drone, following its (smoothed) velocity direction |
| `animate_chase_video.py` | mp4 (3D, needs `opencv-python`): quadrotor with noisy sensors among the random moving balls, realistic chase camera. `--seed N` picks another flight |

Static scenes in 2D: `two_balls`, `centered_ball`, `cup` (3 rectangles), `wall` (1 rectangle).
Static scenes in 3D: `two_balls`, `centered_ball`, `wall` (a box), `window` (a wall of 4 boxes with a window).
All but `two_balls` are traps for purely local methods (straight line + CBF stalls in front of them).
Moving scenes: `crossing` (a patrolling ball, 2D and 3D), `random_balls` (four random walkers, 2D and 3D),
`mixed` (patrolling ball, a small square coming head-on, a static ball; 2D).

## Moving obstacles

In the ideal world the drone is told every obstacle's exact position and velocity at every step, but not what it will do
next; with sensors both are estimated. Planners see a snapshot (no prediction); in the ideal world they replan when
something has moved more than 0.25 m. The CBF handles
what happens between replans. The CBF uses the obstacle's relative velocity and assumes it keeps its velocity,
plus an allowance `OBSTACLE_ACCEL` (scenario.py) for sudden changes such as bounces. With the allowance at 0 a
walker that reverses next to a drone parked at the barrier boundary can cause a collision (see `compare_moving.py`).
Each run deep-copies the scene's obstacles, so the scene itself is never modified.

Run: `python main.py`, `python compare_planners.py`, `python compare_controllers.py`, `python animate.py`
(2D) or `python animate_3d.py` (with `DIM = 3` in `scenario.py`, or the environment variable `DRONE_DIM=3`).
Needs numpy, scipy, matplotlib, pillow. `DIM = 3` in `scenario.py` runs the same code in 3D
(`main.py` and `compare_planners.py` plots are 2D only; use `animate_3d.py` to see a 3D flight).

## Adding an obstacle shape

Give it `signed_distance(points)` (vectorised, negative inside), `distance_info(p)` returning
(distance, gradient, Hessian of the distance function), `ray_distance(origin, directions)`, `moving`, `signature()` and `center`. The planner, safety
filter and simulation need nothing else. Add a branch in `plotting.obstacle_patch` to draw it.

## Known limitations of the sensing

* "Goal reached" means the drone BELIEVES it is within 0.1 m. The true error is about 0.13 m, set by the GPS noise.
* Obstacle velocity needs a few scans: about 0.3 s after an obstacle appears or bounces it is wrong. `OBSTACLE_ACCEL`
  covers this most of the time, not always: gaps get small when several balls close in on the drone, and grazing contact
  is possible (seen once in 10 standard `random_balls` flights with the straight-line planner).
* A moving obstacle that is not a ball is tracked by its visible side only, so its center is biased towards the drone.
  A static one that starts moving is recognised after roughly half a second.
* Space the lidar has not seen is treated as free.
* The map is built with the estimated position (no scan matching / SLAM), so it is smeared by up to 1-2 decimetres.
* GPS noise is white; real GPS errors are correlated over minutes and would shift the arrival point.
* No wind and no computation or measurement delays, and a scan is taken in an instant.
* The CBF does not know about the quadrotor's lag; its margins have to cover it.
* The CBF is not a guarantee. When several balls close in from different sides, no allowed acceleration satisfies every
  constraint. In 200 flights in `random_balls` (A*) this caused 1 collision for the double integrator and 1 for the
  quadrotor with exact knowledge, 0 with sensors (where the margins are wider).

## Known limitations from Part 1

* `v_max` is mostly but not fully respected: LQR cruises ~5-15% above it (peak 2.28 m/s for 2.0).
* MPC treats the moving reference as a fixed target, so with the RRT reference it cruises at ~1 m/s.
  It needs a reference preview over its horizon.
* RRT collision checks sample each segment every 5 cm (error at most 2.5 cm, well inside the 20 cm
  buffer between the planner's clearance and the CBF's).
* Rectangles are axis-aligned (no rotation yet).
* Moving obstacles: a truly instantaneous velocity change can never be fully covered. The allowance buys standoff of
  `OBSTACLE_ACCEL / (k1 k2)` from every moving obstacle, so it slows the drone down (more so in crowded scenes).
  The planners do not predict obstacle motion, so they plan around where obstacles are now.
* In a moving scene the animations show no planned path or search tree (the planner replans many times a run).
* The chase camera takes the drone's heading from its velocity (the point-mass model has no attitude), and matplotlib's 3D
  has no near-plane clipping, so a camera passing very close to or through a large obstacle can render oddly.
  Tested with matplotlib 3.11; camera distance uses a private matplotlib attribute that differs between versions.
* A* uses a grid (`GRID_RES`, 0.2 m in 2D, 0.4 m in 3D). Cells must be entirely free, so the grid path is slightly
  conservative (smoothing tightens it) and a gap narrower than about twice the clearance plus one cell
  diagonal is treated as closed. A finer grid fixes that at a cost that grows quickly with dimension.
* RRT* is random: its path changes with the seed. A* gives the same path every time.

## Next

MPC reference preview, CLF-CBF-QP as an alternative to LQR + CBF, scan matching against the
lidar map to correct the EKF, obstacle motion prediction in the planners, then 3D with a more complex drone model (cascaded: these controllers become the outer loop).
