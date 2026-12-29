"""PID vs LQR vs MPC as the controller. One seed per row; in the noisy world the numbers change a little with the seed.
A run only ends once the drone is within 0.1 m AND slower than 0.2 m/s, so time = time to SETTLE."""
import time
import numpy as np
import scenario
from control import LQRController, MPCController, PIDController
from models import DoubleIntegrator

SETTLE_SPEED = 0.2


def evaluate(label, **kwargs):
    print(f"\n=== {label} ===")
    print(f"{'ctrl':5s} {'reached':>8s} {'t_settle':>9s} {'effort':>8s} {'peak speed':>11s} {'min clear':>10s}")
    for name in ("pid", "lqr", "mpc"):
        _, h = scenario.run_scenario(controller_name=name, goal_speed_tol=SETTLE_SPEED, **kwargs)
        effort = np.sum(h.a_safe**2) * scenario.DT          # integral of |a|^2 dt
        speed = np.linalg.norm(h.x[:, scenario.DIM:], axis=1).max()
        print(f"{name:5s} {str(h.reached):>8s} {h.t[-1]:>8.1f}s {effort:>8.0f} {speed:>9.2f} m/s {h.clearance.min():>8.2f} m")


evaluate("Obstacles + CBF, a_max = 4 m/s^2")
evaluate("No obstacles, TIGHT limit a_max = 1 m/s^2", a_max=1.0, obstacles=[])

m = DoubleIntegrator(dim=scenario.DIM, dt=scenario.DT)
x = np.concatenate([np.ones(scenario.DIM), 0.2 * np.ones(scenario.DIM)])
rp, rv = 1.5 * np.ones(scenario.DIM), np.zeros(scenario.DIM)
print("\ncost per controller call:")
for name, c in (("pid", PIDController(m)), ("lqr", LQRController(m)), ("mpc", MPCController(m))):
    t0 = time.perf_counter()
    for _ in range(300): c.compute(x, rp, rv)
    print(f"  {name}: {(time.perf_counter() - t0) / 300 * 1e3:.2f} ms")
