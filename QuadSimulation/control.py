"""CONTROL: decides HOW to track the reference. Output = desired acceleration.

All controllers treat the drone as a double integrator (acceleration is the input). For the point
mass that is exactly the real drone. For the quadrotor (vehicle.py) they are the OUTER loop of a
cascade, and an inner loop turns the acceleration into tilt and rotor thrusts.
"""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import lsq_linear
from models import double_integrator_matrices


class Controller:
    def compute(self, x, ref_pos, ref_vel):
        """Return the desired acceleration."""
        raise NotImplementedError


class LQRController(Controller):
    """a = -K (x - x_ref), with K from the discrete Riccati equation."""

    def __init__(self, model, q_pos=10.0, q_vel=4.0, r=1.0, a_max=4.0):
        d = model.dim
        A, B = double_integrator_matrices(d, model.dt)
        Q, R = np.diag([q_pos] * d + [q_vel] * d), r * np.eye(d)
        P = solve_discrete_are(A, B, Q, R)
        self.K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        self.a_max = a_max

    def compute(self, x, ref_pos, ref_vel):
        a = -self.K @ (x - np.concatenate([ref_pos, ref_vel]))
        return np.clip(a, -self.a_max, self.a_max)        # LQR cannot plan around the limit: it clips


class PIDController(Controller):
    """a = kp e + ki (integral of e) + kd e',  e = reference position - position, one PID per axis.

    The integral removes a steady error caused by something the model does not know (such as air drag). It only
    integrates close to the reference and is limited (anti-windup): otherwise it would fill up while the drone is held
    back, e.g. by the safety filter, and cause an overshoot afterwards."""

    def __init__(self, model, kp=3.0, ki=0.6, kd=3.2, a_max=4.0, near=1.0, i_max=1.0):
        self.kp, self.ki, self.kd, self.dt, self.a_max = kp, ki, kd, model.dt, a_max
        self.near, self.i_max = near, i_max
        self.d, self.integral = model.dim, np.zeros(model.dim)

    def compute(self, x, ref_pos, ref_vel):
        e, e_dot = ref_pos - x[:self.d], ref_vel - x[self.d:]
        if np.linalg.norm(e) < self.near:
            self.integral = np.clip(self.integral + self.ki * e * self.dt, -self.i_max, self.i_max)
        return np.clip(self.kp * e + self.integral + self.kd * e_dot, -self.a_max, self.a_max)


class MPCController(Controller):
    """Model Predictive Control. Every step, solve for the best acceleration SEQUENCE over a
    horizon, apply only the first one, then solve again from the new state:

        minimize   sum_k  |x_k - x_ref|^2_Q  +  |a_k|^2_R   +  |x_N - x_ref|^2_P   (P = Riccati matrix)
        subject to x_{k+1} = A x_k + B a_k          (double integrator, step dt_mpc)
                   |a_k| <= a_max  for every k       (actuator limit is inside the optimisation)

    Convex QP. Writing the predicted states as  X = Phi x0 + Gamma U  turns it into a bounded
    least-squares problem in the acceleration sequence U, which scipy solves exactly.
    With the Riccati matrix as terminal cost and no active limits this equals the LQR designed at
    the MPC step. The reference is held constant over the horizon (a full planned path could be
    previewed instead, e.g. from RRT).
    """

    def __init__(self, model, horizon=20, dt_mpc=0.1, q_pos=10.0, q_vel=4.0, r=1.0, a_max=4.0):
        d, N = model.dim, horizon
        self.model, self.d, self.N, self.a_max = model, d, N, a_max
        A, B = double_integrator_matrices(d, dt_mpc)

        # Weights are per-second quantities, rescaled for the MPC step so tuning matches LQR.
        s = dt_mpc / model.dt
        Q, R = s * np.diag([q_pos] * d + [q_vel] * d), s * r * np.eye(d)
        P = solve_discrete_are(A, B, Q, R)               # terminal cost = infinite-horizon LQR cost

        # Prediction matrices:  [x_1; ...; x_N] = Phi x0 + Gamma [a_0; ...; a_{N-1}]
        n = 2 * d
        self.Phi = np.vstack([np.linalg.matrix_power(A, k + 1) for k in range(N)])
        self.Gamma = np.zeros((N * n, N * d))
        for k in range(N):
            for j in range(k + 1):
                self.Gamma[k * n:(k + 1) * n, j * d:(j + 1) * d] = np.linalg.matrix_power(A, k - j) @ B

        # Cost as least squares |W (X - X_ref)|^2 + |sqrt(R) U|^2. M never changes: build it once.
        W = np.zeros((N * n, N * n))
        for k in range(N):
            W[k * n:(k + 1) * n, k * n:(k + 1) * n] = np.linalg.cholesky(P if k == N - 1 else Q).T
        self.W = W
        self.M = np.vstack([W @ self.Gamma, np.kron(np.eye(N), np.linalg.cholesky(R).T)])

    def compute(self, x, ref_pos, ref_vel):
        x_ref = np.tile(np.concatenate([ref_pos, ref_vel]), self.N)
        y = np.concatenate([self.W @ (x_ref - self.Phi @ x), np.zeros(self.N * self.d)])
        U = lsq_linear(self.M, y, bounds=(-self.a_max, self.a_max), method="bvls").x
        return U[:self.d]
