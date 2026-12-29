"""ESTIMATION: where am I? An extended Kalman filter fusing IMU (fast, drifts) and GPS (slow, does not drift).

State  s = [ p (dim), v (dim), yaw, accelerometer bias (dim), gyro bias ]

Prediction, driven by the IMU at every time step (R = rotation(yaw), body to world):
    a    = R (accel_measured - accel_bias)               <- nonlinear in the state: this is why it is an EKF
    p   += v dt + 1/2 a dt^2
    v   += a dt
    yaw += (gyro_measured - gyro_bias) dt                (biases: constant + slow random walk)
Correction, at every GPS fix:  z = [p, v] + noise         (linear)

GPS never measures yaw or the biases directly. The filter infers them, because a wrong yaw or bias makes the
predicted velocity drift away from the GPS in a characteristic direction. Yaw is therefore only observable while
the drone ACCELERATES; at constant speed the filter relies on the gyro.

`QuadrotorEkf` is the same filter for a vehicle that tilts: the heading becomes the full attitude, and gravity enters.
"""
import numpy as np
from sensors import cross_matrix, exp_rotation, rotation


class Ekf:
    def __init__(self, dim, dt, gps, imu, z_gps, accel_mean, gyro_mean, yaw, yaw_std, n_fixes, n_imu):
        """Start from a calibration at rest: `z_gps`, `accel_mean`, `gyro_mean` are averages of `n_fixes` GPS fixes and
        `n_imu` IMU samples (at rest, whatever the IMU reads is bias); `yaw` is an initial compass heading."""
        d = self.dim = dim
        self.dt, self.gps, self.imu = dt, gps, imu               # only their noise levels ("data sheet") are used
        self.p, self.v, self.yaw = slice(0, d), slice(d, 2 * d), 2 * d
        self.ba, self.bg = slice(2 * d + 1, 3 * d + 1), 3 * d + 1
        self.s = np.concatenate([z_gps[:d], np.zeros(d), [yaw], accel_mean, gyro_mean])
        std = np.concatenate([np.full(d, gps.pos_std / np.sqrt(n_fixes)), np.full(d, 0.01), [yaw_std],
                              np.full(d, imu.accel_std / np.sqrt(n_imu)), [imu.gyro_std / np.sqrt(n_imu)]])
        self.P = np.diag(std**2)
        self.H = np.eye(2 * d, 3 * d + 2)
        self.R_gps = np.diag([gps.pos_std**2] * d + [gps.vel_std**2] * d)

    def motion(self, s, accel, gyro):
        """The nonlinear motion model."""
        dt, s = self.dt, s.copy()
        a = rotation(s[self.yaw], self.dim) @ (accel - s[self.ba])
        s[self.p] += s[self.v] * dt + 0.5 * a * dt**2
        s[self.v] += a * dt
        s[self.yaw] += (gyro[0] - s[self.bg]) * dt
        return s

    def jacobian(self, s, accel):
        """d motion / d s."""
        d, dt, n = self.dim, self.dt, len(s)
        R = rotation(s[self.yaw], d)
        dR = rotation(s[self.yaw] + np.pi / 2, d)                # derivative of R with respect to yaw ...
        if d == 3:
            dR[2, 2] = 0.0                                       # ... which leaves the vertical axis alone
        da_dyaw = dR @ (accel - s[self.ba])
        F = np.eye(n)
        F[self.p, self.v] = dt * np.eye(d)
        F[self.p, self.yaw], F[self.v, self.yaw] = 0.5 * dt**2 * da_dyaw, dt * da_dyaw
        F[self.p, self.ba], F[self.v, self.ba] = -0.5 * dt**2 * R, -dt * R
        F[self.yaw, self.bg] = -dt
        return F

    def predict(self, accel, gyro):
        d, dt, imu = self.dim, self.dt, self.imu
        F = self.jacobian(self.s, accel)
        self.s = self.motion(self.s, accel, gyro)
        Q = np.zeros_like(self.P)
        G = np.vstack([0.5 * dt**2 * np.eye(d), dt * np.eye(d)])  # accelerometer noise enters like an acceleration
        Q[:2 * d, :2 * d] = imu.accel_std**2 * G @ G.T            # (isotropic, so the rotation cancels)
        Q[self.yaw, self.yaw] = (imu.gyro_std * dt)**2
        Q[self.ba, self.ba] = imu.accel_bias_walk**2 * dt * np.eye(d)
        Q[self.bg, self.bg] = imu.gyro_bias_walk**2 * dt
        self.P = F @ self.P @ F.T + Q

    def update_gps(self, z):
        S = self.H @ self.P @ self.H.T + self.R_gps
        K = np.linalg.solve(S, self.H @ self.P).T
        self.correct(K @ (z - self.x))
        I_KH = np.eye(len(self.P)) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_gps @ K.T       # Joseph form: stays symmetric positive definite

    def correct(self, delta):
        self.s = self.s + delta

    # ---- what the rest of the system uses ------------------------------------------------
    @property
    def x(self):
        """Estimated [position, velocity], the state the controllers expect."""
        return self.s[:2 * self.dim].copy()

    @property
    def attitude(self):
        """Estimated body-to-world rotation matrix."""
        return rotation(self.s[self.yaw], self.dim)

    @property
    def gyro_bias(self):
        return self.s[self.bg:]

    def std(self, part):
        """Largest standard deviation over all directions of `part` (self.p or self.v)."""
        return float(np.sqrt(np.linalg.eigvalsh(self.P[part, part])[-1]))


class QuadrotorEkf(Ekf):
    """The attitude is a rotation matrix R, which cannot simply be added to. So the filter keeps R itself outside the
    state vector and estimates its small ERROR, a rotation vector `att` in the body frame (1 number in 2D, 3 in 3D):
        R_true = R exp(att)           "error-state" EKF. After each correction att is folded into R and starts at 0 again.

    Prediction:  p'' = R (accel_measured - accel_bias) - g e,    R' = R [gyro_measured - gyro_bias]x
    Gravity helps: a wrong tilt makes the filter mistake part of g for a horizontal acceleration (0.17 m/s^2 per degree),
    which the GPS soon contradicts. So tilt is well observable even in steady flight; rotation about the vertical is not.

    s = [p, v, accel bias, gyro bias], covariance P over [p, v, att, accel bias, gyro bias].
    """

    def __init__(self, dim, dt, gps, imu, z_gps, accel_mean, gyro_mean, R0, att_std, n_fixes, n_imu, gravity):
        d, n = self.dim, self.n = dim, len(gyro_mean)
        self.dt, self.gps, self.imu = dt, gps, imu
        self.g = gravity * np.eye(d)[-1]
        self.p, self.v, self.att = slice(0, d), slice(d, 2 * d), slice(2 * d, 2 * d + n)
        self.ba, self.bg = slice(2 * d + n, 3 * d + n), slice(3 * d + n, 3 * d + 2 * n)
        self.R = R0
        g_body = R0.T @ self.g                                   # at rest the accelerometer should read this
        self.s = np.concatenate([z_gps[:d], np.zeros(d), accel_mean - g_body, gyro_mean])
        P = np.zeros((3 * d + 2 * n,) * 2)
        P[self.p, self.p] = gps.pos_std**2 / n_fixes * np.eye(d)
        P[self.v, self.v] = 0.01**2 * np.eye(d)
        P[self.att, self.att] = np.diag(att_std**2)
        P[self.ba, self.ba] = imu.accel_std**2 / n_imu * np.eye(d)
        P[self.bg, self.bg] = imu.gyro_std**2 / n_imu * np.eye(n)
        M = np.eye(len(P))                                       # at rest a tilt error and an accelerometer bias look the
        M[self.ba, self.att] = self._turned(g_body)              # same: whatever tilt error there is, the bias absorbs it
        self.P = M @ P @ M.T
        self.H = np.eye(2 * d, len(P))
        self.R_gps = np.diag([gps.pos_std**2] * d + [gps.vel_std**2] * d)

    @staticmethod
    def _turned(u):
        """d (exp(att) u) / d att at att = 0."""
        return np.array([[-u[1]], [u[0]]]) if len(u) == 2 else -cross_matrix(u)

    def predict(self, accel, gyro):
        d, n, dt, imu, I = self.dim, self.n, self.dt, self.imu, np.eye(self.dim)
        force, omega = accel - self.s[2 * d:3 * d], gyro - self.s[3 * d:]
        a = self.R @ force - self.g
        turn = exp_rotation(omega * dt, d)
        F = np.eye(len(self.P))
        F[self.p, self.v] = dt * I
        F[self.v, self.att], F[self.v, self.ba] = dt * self.R @ self._turned(force), -dt * self.R
        F[self.p, self.att], F[self.p, self.ba] = 0.5 * dt * F[self.v, self.att], 0.5 * dt * F[self.v, self.ba]
        F[self.att, self.att] = turn.T if n == 3 else 1.0
        F[self.att, self.bg] = -dt * np.eye(n)
        self.s[self.p] += self.s[self.v] * dt + 0.5 * a * dt**2
        self.s[self.v] += a * dt
        self.R = self.R @ turn
        Q = np.zeros_like(self.P)
        G = np.vstack([0.5 * dt**2 * I, dt * I])
        Q[:2 * d, :2 * d] = imu.accel_std**2 * G @ G.T
        Q[self.att, self.att] = (imu.gyro_std * dt)**2 * np.eye(n)
        Q[self.ba, self.ba] = imu.accel_bias_walk**2 * dt * I
        Q[self.bg, self.bg] = imu.gyro_bias_walk**2 * dt * np.eye(n)
        self.P = F @ self.P @ F.T + Q

    def correct(self, delta):
        self.s = self.s + np.concatenate([delta[:2 * self.dim], delta[self.ba], delta[self.bg]])
        self.R = self.R @ exp_rotation(delta[self.att], self.dim)
        U, _, Vt = np.linalg.svd(self.R)                         # remove rounding errors: exactly a rotation again
        self.R = U @ Vt

    @property
    def attitude(self):
        return self.R

    @property
    def gyro_bias(self):
        return self.s[3 * self.dim:]
