"""AVOIDANCE (safety filter): modifies the acceleration command so the drone never enters
unsafe sets. It sits between the controller and the drone."""
import numpy as np
from scipy.optimize import minimize
from sets import Ball


class SafetyFilter:
    def filter(self, x, a_nom, obstacles, pos_uncertainty=0.0, vel_uncertainty=0.0):
        """Return the safe acceleration closest to a_nom."""
        raise NotImplementedError


class PassThrough(SafetyFilter):
    """No safety filter: trust the nominal controller (useful as a baseline)."""
    def filter(self, x, a_nom, obstacles, pos_uncertainty=0.0, vel_uncertainty=0.0):
        return a_nom


class CbfQpFilter(SafetyFilter):
    """Control Barrier Function safety filter, solved as a small QP every step:

        minimize   || a - a_nom ||^2                 (stay as close to the nominal command as possible)
        subject to  one CBF constraint per obstacle   (never reduce the gap to an obstacle too fast)

    Barrier:  h = distance between the drone set and the obstacle set  (>= 0 means safe).
    The command a acts on h only through the second derivative (a -> v -> position), so we use
    a high-order CBF:   h_ddot + (k1 + k2) h_dot + k1 k2 h >= 0
    Let n and H be the gradient and Hessian of the obstacle's distance function at the drone
    (every obstacle shape provides them, see sets.py). For an obstacle moving with velocity w, only
    the RELATIVE velocity u = v - w matters:
        h_dot  = n.u
        h_ddot = u' H u + n.a                          <- the only term containing a (linear!)
    (the obstacle's acceleration w' is not known). Its worst case is allowed for with `obstacle_accel`,
    an assumed bound on how hard a moving obstacle can accelerate, which adds that much to the right-hand
    side: n . a  >=  -u' H u - (k1 + k2) n.u - k1 k2 h + obstacle_accel   (moving obstacles only).
    0 means "assume every obstacle keeps its velocity"; sudden velocity changes (bounces, jolts) can then
    break safety. A larger value is safer and more conservative. A truly instantaneous change can never
    be fully covered.
    For a ball H = (I - n n')/d (curved); for the flat face of a rectangle H = 0; at a rectangle's
    corner it behaves like a point.

    The drone set is inflated by `margin` (+ `pos_uncertainty`, which is 0 when the state is exact).
    `vel_uncertainty` (also 0 when exact) bounds the error of the estimated velocity: h_dot could be that much
    lower than it looks, so (k1 + k2) vel_uncertainty is added to the right-hand side.
    """

    def __init__(self, model, drone_radius, margin=0.1, k1=2.0, k2=2.0, a_max=4.0,
                 influence_dist=8.0, slack_weight=1e4, obstacle_accel=0.0):
        self.model, self.drone_radius, self.margin = model, drone_radius, margin
        self.k1, self.k2, self.a_max = k1, k2, a_max
        self.influence_dist, self.slack_weight = influence_dist, slack_weight
        self.obstacle_accel = obstacle_accel    # assumed worst-case acceleration of MOVING obstacles [m/s^2]
        self.intervened = False            # for logging / plotting

    def _constraints(self, x, obstacles, pos_uncertainty, vel_uncertainty):
        """Build  A a >= b  (one row per nearby obstacle)."""
        p, v = self.model.position(x), self.model.velocity(x)
        drone = Ball(p, self.drone_radius + self.margin + pos_uncertainty)    # inflated drone set
        A, b = [], []
        for obs in obstacles:
            h = drone.distance_to(obs)                         # barrier value (gap between sets)
            if h > self.influence_dist:
                continue                                       # too far to matter
            _, n, H = obs.distance_info(p)
            u = v - obs.velocity                               # velocity relative to the obstacle (0 offset if static)
            A.append(n)
            extra = self.obstacle_accel if obs.moving else 0.0     # static obstacles do not accelerate
            extra += (self.k1 + self.k2) * vel_uncertainty
            b.append(-(u @ H @ u) - (self.k1 + self.k2) * (n @ u) - self.k1 * self.k2 * h + extra)
        return np.array(A), np.array(b)

    def filter(self, x, a_nom, obstacles, pos_uncertainty=0.0, vel_uncertainty=0.0):
        A, b = self._constraints(x, obstacles, pos_uncertainty, vel_uncertainty)
        a_nom = np.clip(a_nom, -self.a_max, self.a_max)
        self.intervened = False
        if len(A) == 0:
            return a_nom

        # Variables z = [a, slack]. A shared slack keeps the QP always feasible when the
        # actuator limits cannot satisfy every constraint (it is penalised very heavily).
        d, rho = len(a_nom), self.slack_weight
        cost = lambda z: np.sum((z[:d] - a_nom) ** 2) + rho * z[d] ** 2
        grad = lambda z: np.concatenate([2 * (z[:d] - a_nom), [2 * rho * z[d]]])
        cbf = {"type": "ineq",
               "fun": lambda z: A @ z[:d] + z[d] - b,
               "jac": lambda z: np.hstack([A, np.ones((len(A), 1))])}
        bounds = [(-self.a_max, self.a_max)] * d + [(0, None)]
        res = minimize(cost, np.concatenate([a_nom, [0.0]]), jac=grad, bounds=bounds,
                       constraints=[cbf], method="SLSQP", options={"ftol": 1e-10, "maxiter": 100})
        a_safe = np.clip(res.x[:d], -self.a_max, self.a_max)
        self.intervened = bool(np.linalg.norm(a_safe - a_nom) > 1e-3)
        return a_safe
