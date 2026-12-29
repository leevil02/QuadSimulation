"""The closed loop. The simulation knows the truth; every decision is made from the navigation's BELIEF about it
(exact in Part 1's ideal world, estimated from noisy sensors in Part 2, see navigation.py).
Reading this file should explain the whole architecture."""
from dataclasses import dataclass, field
import numpy as np
from navigation import PerfectNavigation
from sets import Ball


@dataclass
class History:
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)           # TRUE state [position, velocity]
    x_hat: list = field(default_factory=list)       # the state the drone believed it was in
    R: list = field(default_factory=list)           # true attitude (body-to-world rotation matrix)
    a_nom: list = field(default_factory=list)       # acceleration the controller wanted
    a_safe: list = field(default_factory=list)      # acceleration after the safety filter
    clearance: list = field(default_factory=list)   # gap to the nearest obstacle [m]
    obstacles: list = field(default_factory=list)   # TRUE obstacle signatures at every step (obstacles may move)
    nav: list = field(default_factory=list)         # EKF state and perceived obstacles (None in the ideal world)


def run(model, vehicle, planner, controller, safety, goal, obstacles,
        drone_radius=0.3, goal_tol=0.1, goal_speed_tol=None, max_time=60.0, seed=0,
        navigation=None):
    """`vehicle` is what really flies (vehicle.py); `model` is the double integrator the outer loop is designed with.

    Runs until the drone is within goal_tol of the goal (and, if goal_speed_tol is given,
    slower than that, i.e. it has actually settled rather than flown through).
    max_time is only a safety cap so a failed run (stuck, unstable) cannot loop forever.

    The drone decides that it has arrived from its BELIEF; `final_error` is how far from the goal it really is.

    Obstacles may move (obstacle.motion). In the ideal world the drone is told their exact positions and velocities
    at every step, but not what they will do next; with sensors it has to find them itself. `seed` drives the random obstacle motions. The obstacle objects
    are modified during the run, so pass copies if you want to reuse them."""
    rng = np.random.default_rng(seed)
    navigation = navigation or PerfectNavigation()
    navigation.start(vehicle, obstacles)
    hist = History()
    reached = collided = False

    for k in range(int(max_time / model.dt)):
        belief = navigation.belief()                             # everything the drone knows
        p = model.position(belief.x)

        # 1. PLAN      -> where to go
        ref_pos, ref_vel = planner.plan(p, goal, belief.planner_obstacles)
        # 2. CONTROL   -> desired acceleration to get there
        a_nom = controller.compute(belief.x, ref_pos, ref_vel)
        # 3. AVOID     -> closest acceleration that keeps the drone out of the unsafe sets
        a_safe = safety.filter(belief.x, a_nom, belief.safety_obstacles,
                               belief.pos_uncertainty, belief.vel_uncertainty)
        # 4. ACT       -> the drone moves (a quadrotor tilts to do so, see vehicle.py)
        vehicle.step(a_safe, belief, navigation)
        x = vehicle.x
        for o in obstacles:                                      # the obstacles move too
            o.step(model.dt, rng)

        # 5. SENSE     -> update the belief
        navigation.observe(k + 1, x, vehicle.R, obstacles)
        x_hat = navigation.belief().x

        # 6. SAFETY CHECK, using sets (on the truth)
        drone = Ball(model.position(x), drone_radius)
        clearance = min((drone.distance_to(o) for o in obstacles), default=np.inf)
        if clearance < 0 and not collided:
            collided = True
            print(f"COLLISION at t={(k + 1) * model.dt:.2f}s")

        hist.t.append((k + 1) * model.dt); hist.x.append(x.copy())
        hist.x_hat.append(x_hat.copy()); hist.R.append(vehicle.R.copy()); hist.nav.append(navigation.record())
        hist.a_nom.append(a_nom); hist.a_safe.append(a_safe); hist.clearance.append(clearance)
        hist.obstacles.append([o.signature() for o in obstacles])

        # 7. TERMINATE when the drone believes it has arrived
        close = np.linalg.norm(model.position(x_hat) - goal) < goal_tol
        slow = goal_speed_tol is None or np.linalg.norm(model.velocity(x_hat)) < goal_speed_tol
        if close and slow:
            reached = True
            break

    print(f"{'Goal reached' if reached else 'GOAL NOT REACHED'} at t={hist.t[-1]:.2f}s, "
          f"min clearance {min(hist.clearance):.2f} m")
    for name in hist.__dataclass_fields__:
        if name not in ("obstacles", "nav"):
            setattr(hist, name, np.array(getattr(hist, name)))
    # one array (steps, signature length) per obstacle, to replay moving obstacles
    hist.obstacle_tracks = [np.array([step[k] for step in hist.obstacles]) for k in range(len(obstacles))]
    hist.reached, hist.collided = reached, collided
    hist.final_error = float(np.linalg.norm(model.position(x) - goal))
    return hist
