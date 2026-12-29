"""VEHICLE: the thing that actually flies, i.e. how an acceleration command from the outer loop becomes motion.

  PointMassVehicle    the double integrator: the commanded acceleration happens instantly.
  QuadrotorVehicle    a rigid body with rotors that only push along its own "up" axis. To accelerate sideways it must
                      first TILT, which takes time. In 2D it is a planar quadrotor (two rotors, one tilt angle) in the
                      vertical x-z plane, in 3D a full quadrotor (four rotors, three rotation axes).

Planner, controllers and safety filter do not change: they still think in positions, velocities and accelerations and
form the OUTER loop. The quadrotor adds a fast INNER loop (cascade) that turns the acceleration into rotor thrusts.

Interface: `x` = [position, velocity], `R` = body-to-world rotation matrix, `step(a_cmd, belief, navigation)`.
A vehicle feeds the IMU (`navigation.imu`) while it moves, because only it knows the forces that act on it.
"""
import numpy as np
from sensors import exp_rotation, rotation

GRAVITY = 9.81


class PointMassVehicle:
    def __init__(self, model, x0, airframe, seed=0):
        self.model, self.airframe = model, airframe              # airframe: models.YawDrift, the wandering heading
        self.x, self.rng = np.asarray(x0, float), np.random.default_rng([seed, 1])
        self.R = rotation(airframe.yaw, model.dim)

    def step(self, a_cmd, belief, navigation):
        a = self.R @ belief.R.T @ a_cmd                          # applied in the body frame: a heading error turns it
        self.x = self.model.step(self.x, a)
        R, rate = self.R, self.airframe.rate
        self.airframe.step(self.model.dt, self.rng)
        self.R = rotation(self.airframe.yaw, self.model.dim)
        navigation.imu(a, R, np.array([rate]))


class QuadrotorVehicle:
    """Rigid body, with "up" the last axis e (T = total thrust, f = rotor thrusts, w = body rates):

        m p'' = T R e - m g e - c p'            thrust along the tilted body axis, gravity, linear air drag
        J w'  = tau - w x J w                   (T, tau) = M f   (mixer)
        f'    = (f_cmd - f) / tau_motor         rotors need time to spin up; 0 <= f <= f_max

    Inner loop at 1/h Hz (250 Hz by default):  desired force  F = m (a_cmd + g e)
        thrust     T   = F . (R e)
        attitude   tau = J (k_att * angle_error - k_rate * w)      tilt so that the body axis points along F
    It uses the ESTIMATED attitude and rates. Drag is not compensated: the controllers do not know about it.
    """

    def __init__(self, dim, dt, x0, substeps=5, mass=1.0, arm=0.17, drag=0.2, inertia=(0.01, 0.01, 0.018),
                 thrust_to_weight=2.2, motor_tau=0.04, k_att=150.0, k_rate=22.0, k_yaw=9.0, k_yaw_rate=6.0):
        self.dim, self.h, self.substeps = dim, dt / substeps, substeps
        self.mass, self.drag, self.motor_tau = mass, drag, motor_tau
        self.x, self.R = np.asarray(x0, float), np.eye(dim)
        self.up = np.eye(dim)[-1]
        if dim == 2:                                             # rotors: left, right. Positive tilt = counter-clockwise
            self.J, self.mixer = np.array([inertia[0]]), np.array([[1.0, 1.0], [-arm, arm]])
            self.k_att, self.k_rate = np.array([k_att]), np.array([k_rate])
        else:                                                    # "x" layout; diagonal rotors spin the same way
            s, kappa = arm / np.sqrt(2), 0.02                    # kappa: drag torque per thrust [m]
            self.J = np.asarray(inertia, float)
            self.mixer = np.array([[1, 1, 1, 1], [s, s, -s, -s], [-s, s, s, -s], [kappa, -kappa, kappa, -kappa]])
            self.k_att, self.k_rate = np.array([k_att, k_att, k_yaw]), np.array([k_rate, k_rate, k_yaw_rate])
        self.unmix = np.linalg.inv(self.mixer)
        n = self.mixer.shape[1]
        self.f_max = thrust_to_weight * mass * GRAVITY / n
        self.f = np.full(n, mass * GRAVITY / n)                  # starts hovering
        self.omega = np.zeros(len(self.J))

    def rotor_command(self, a_cmd, R, omega):
        """The inner loop. R, omega: attitude and body rates as the drone believes them."""
        F = self.mass * (a_cmd + GRAVITY * self.up)
        b = R.T @ F / np.linalg.norm(F)                          # desired thrust direction, seen from the body
        if self.dim == 2:
            error = np.array([np.arctan2(-b[0], b[1])])
        else:
            sin = np.hypot(b[0], b[1])
            tilt = np.arctan2(sin, b[2]) / max(sin, 1e-9)
            error = np.array([-b[1] * tilt, b[0] * tilt, -np.arctan2(R[1, 0], R[0, 0])])      # and keep yaw at 0
        tau = self.J * (self.k_att * error - self.k_rate * omega)
        T = max(F @ R @ self.up, 0.0)
        return np.clip(self.unmix @ np.concatenate([[T], tau]), 0.0, self.f_max)

    def step(self, a_cmd, belief, navigation):
        d, h = self.dim, self.h
        for _ in range(self.substeps):
            command = self.rotor_command(a_cmd, *navigation.attitude())
            self.f = self.f + (command - self.f) * (1 - np.exp(-h / self.motor_tau))
            wrench = self.mixer @ self.f
            p, v = self.x[:d], self.x[d:]
            specific = (wrench[0] * self.R @ self.up - self.drag * v) / self.mass       # all forces but gravity: what an
            a = specific - GRAVITY * self.up                                            # accelerometer feels
            R, omega = self.R, self.omega
            gyroscopic = np.cross(omega, self.J * omega) if d == 3 else 0.0
            self.x = np.concatenate([p + v * h + 0.5 * a * h**2, v + a * h])
            self.R = R @ exp_rotation(omega * h, d)
            self.omega = omega + h * (wrench[1:] - gyroscopic) / self.J
            navigation.imu(specific, R, omega)
