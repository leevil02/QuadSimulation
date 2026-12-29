"""Drone dynamics.

Part 1 uses a point-mass double integrator: state x = [position (dim), velocity (dim)],
input u = acceleration. `dim` = 2 now, 3 later.

Any future (more complex) model only has to provide the same small interface:
    dim, dt, u_min, u_max, step(x, u, w=None), position(x), velocity(x)
"""
import numpy as np


def double_integrator_matrices(dim, dt):
    """Exact discretisation of  p' = v, v' = a  for a constant acceleration over dt.
    Also used by the controllers as their 'virtual' model (see control.py)."""
    I, Z = np.eye(dim), np.zeros((dim, dim))
    A = np.block([[I, dt * I], [Z, I]])
    B = np.vstack([0.5 * dt**2 * I, dt * I])
    return A, B


class DoubleIntegrator:
    def __init__(self, dim=2, dt=0.02, a_max=4.0):
        self.dim, self.dt = dim, dt
        self.nx, self.nu = 2 * dim, dim
        self.u_min, self.u_max = -a_max * np.ones(dim), a_max * np.ones(dim)   # actuator limits
        self.A, self.B = double_integrator_matrices(dim, dt)

    def step(self, x, u):
        """Advance one dt."""
        return self.A @ x + self.B @ u

    def position(self, x):  return x[:self.dim]
    def velocity(self, x):  return x[self.dim:]


class YawDrift:
    """Part 2: the airframe's heading. Nothing controls it; it wanders slowly (random yaw rate with standard deviation
    `rate_std` and correlation time `tau`). It does not affect the double integrator itself, but the IMU and the lidar
    are bolted to the airframe and measure in its frame, so the drone has to estimate it."""

    def __init__(self, yaw=0.0, rate_std=0.1, tau=2.0):
        self.yaw, self.rate, self.rate_std, self.tau = yaw, 0.0, rate_std, tau

    def step(self, dt, rng):
        self.yaw += self.rate * dt
        self.rate += -self.rate / self.tau * dt + self.rate_std * np.sqrt(2 * dt / self.tau) * rng.normal()
