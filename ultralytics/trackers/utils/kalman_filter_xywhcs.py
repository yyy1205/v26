# Ultralytics AGPL-3.0 License
"""[12D-OBB] Constrained double-angle filter; see TRACKING_12D.md.

State: [x,y,w,h,c,s,vx,vy,vw,vh,vc,vs], c=cos(2 theta), s=sin(2 theta).
This is a local Gaussian approximation, NOT an exact circular posterior or a
coordinated-turn center-motion model. Each call advances one tracking frame.
"""

import numpy as np

from .kalman_filter import KalmanFilterXYWH


class KalmanFilterXYWHCS(KalmanFilterXYWH):
    ndim = 6
    state_dim = 12
    min_direction_norm = 1e-4

    def __init__(self, angle_measurement_std=np.deg2rad(5),
                 angle_process_std=np.deg2rad(2), angular_velocity_std=np.deg2rad(1),
                 radial_variance=1e-6):
        super().__init__()
        values = (angle_measurement_std, angle_process_std, angular_velocity_std, radial_variance)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("12D noise parameters must be finite and positive")
        self.angle_measurement_std = float(angle_measurement_std)
        self.angle_process_std = float(angle_process_std)
        self.angular_velocity_std = float(angular_velocity_std)
        self.radial_variance = float(radial_variance)
        self._motion_mat = np.eye(12)
        self._motion_mat[:6, 6:] = np.eye(6)
        self._update_mat = np.eye(6, 12)

    @staticmethod
    def encode(xywha):
        """Encode canonical long-edge xywha; input angle is radians, any branch."""
        box = np.asarray(xywha, dtype=float)
        if box.shape != (5,) or not np.all(np.isfinite(box)) or np.any(box[2:4] <= 0):
            raise ValueError("Expected finite xywha with positive dimensions")
        return np.r_[box[:4], np.cos(2 * box[4]), np.sin(2 * box[4])]

    def _measurement(self, measurement):
        z = np.array(measurement, dtype=float, copy=True)
        if z.shape != (6,) or not np.all(np.isfinite(z)) or np.any(z[2:4] <= 0):
            raise ValueError("12D filter requires six finite xywhcs observations, w/h > 0")
        norm = np.linalg.norm(z[4:6])
        if norm < self.min_direction_norm:
            raise ValueError("Invalid zero direction observation")
        z[4:6] /= norm
        return z

    @staticmethod
    def _symmetric(matrix):
        return (matrix + matrix.T) * 0.5

    @staticmethod
    def constraint_map(mean):
        """Return g(x), full J_g. Velocity is the derivative of normalized q.

        [12D-OBB] Both q and u are transformed; B includes dependence of the
        tangent velocity on q. Covariance cross-blocks must not be discarded.
        """
        out = np.array(mean, dtype=float, copy=True)
        q, u = out[4:6].copy(), out[10:12].copy()
        r = np.linalg.norm(q)
        if r < KalmanFilterXYWHCS.min_direction_norm:
            raise ValueError("Degenerate direction; use constrain() with a valid fallback")
        a = np.eye(2) / r - np.outer(q, q) / r**3
        dot = q @ u
        b = -(np.outer(u, q) + np.outer(q, u) + dot * np.eye(2)) / r**3
        b += 3 * dot * np.outer(q, q) / r**5
        out[4:6], out[10:12] = q / r, a @ u
        jac = np.eye(12)
        jac[4:6, 4:6] = a
        jac[10:12, 4:6] = b
        jac[10:12, 10:12] = a
        return out, jac

    def constrain(self, mean, covariance, fallback=None):
        mean = np.array(mean, dtype=float, copy=True)
        covariance = np.array(covariance, dtype=float, copy=True)
        if mean.shape != (12,) or covariance.shape != (12, 12):
            raise ValueError("Expected a 12D mean and 12x12 covariance")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            raise ValueError("Non-finite filter state")
        if np.linalg.norm(mean[4:6]) < self.min_direction_norm:
            # Lost/cancelled direction: retain last valid orientation, reset rate,
            # and inflate uncertainty. Do not normalize a near-zero vector.
            if fallback is None or np.linalg.norm(fallback[4:6]) < self.min_direction_norm:
                raise ValueError("Direction collapsed without a valid fallback")
            mean[4:6] = fallback[4:6] / np.linalg.norm(fallback[4:6])
            mean[10:12] = 0
            ids = [4, 5, 10, 11]
            covariance[ids, :] = 0
            covariance[:, ids] = 0
            covariance[4:6, 4:6] = np.eye(2) * (2 * np.deg2rad(30))**2
            covariance[10:12, 10:12] = np.eye(2) * (2 * np.deg2rad(10))**2
        out, jac = self.constraint_map(mean)
        return out, self._symmetric(jac @ covariance @ jac.T)

    def _direction_cov(self, q, angle_std, radial=False):
        q = q / np.linalg.norm(q)
        tangent = np.array([-q[1], q[0]])
        cov = 4 * angle_std**2 * np.outer(tangent, tangent)
        if radial:
            cov += self.radial_variance * np.outer(q, q)
        return cov

    def initiate(self, measurement):
        z = self._measurement(measurement)
        mean = np.r_[z, np.zeros(6)]
        p = np.zeros((12, 12))
        sizes = z[[2, 3, 2, 3]]
        p[:4, :4] = np.diag((2 * self._std_weight_position * sizes)**2)
        p[6:10, 6:10] = np.diag((10 * self._std_weight_velocity * sizes)**2)
        p[4:6, 4:6] = self._direction_cov(z[4:6], 2 * self.angle_measurement_std)
        p[10:12, 10:12] = self._direction_cov(z[4:6], 10 * self.angular_velocity_std)
        return self.constrain(mean, p)

    def predict(self, mean, covariance):
        sizes = np.maximum(mean[[2, 3, 2, 3]], 1e-3)
        q = np.zeros((12, 12))
        q[:4, :4] = np.diag((self._std_weight_position * sizes)**2)
        q[6:10, 6:10] = np.diag((self._std_weight_velocity * sizes)**2)
        q[4:6, 4:6] = self._direction_cov(mean[4:6], self.angle_process_std)
        q[10:12, 10:12] = self._direction_cov(mean[4:6], self.angular_velocity_std)
        predicted = self._motion_mat @ mean
        p = self._motion_mat @ covariance @ self._motion_mat.T + q
        return self.constrain(predicted, p, fallback=mean)

    def multi_predict(self, mean, covariance):
        if len(mean) == 0:
            return np.empty((0, 12)), np.empty((0, 12, 12))
        states = [self.predict(m, p) for m, p in zip(mean, covariance)]
        return np.stack([a for a, _ in states]), np.stack([b for _, b in states])

    def _measurement_cov(self, mean, confidence=None):
        r = np.zeros((6, 6))
        sizes = np.maximum(mean[[2, 3, 2, 3]], 1e-3)
        r[:4, :4] = np.diag((self._std_weight_position * sizes)**2)
        r[4:6, 4:6] = self._direction_cov(mean[4:6], self.angle_measurement_std, radial=True)
        # Detection confidence is NOT calibrated orientation confidence.
        if confidence is not None:
            r[:4, :4] *= max(1 - float(confidence), 0.05)
        return r

    def project(self, mean, covariance, confidence=None):
        h = self._update_mat
        return h @ mean, self._symmetric(h @ covariance @ h.T + self._measurement_cov(mean, confidence))

    def update(self, mean, covariance, measurement, confidence=None):
        z = self._measurement(measurement)
        h = self._update_mat
        r = self._measurement_cov(mean, confidence)
        # [12D-OBB] Align R with the observation's local tangent (not fixed c/s axes).
        r[4:6, 4:6] = self._direction_cov(z[4:6], self.angle_measurement_std, radial=True)
        innovation_cov = self._symmetric(h @ covariance @ h.T + r)
        k = np.linalg.solve(innovation_cov, (covariance @ h.T).T).T
        updated = mean + k @ (z - h @ mean)
        a = np.eye(12) - k @ h
        p = a @ covariance @ a.T + k @ r @ k.T  # Joseph form: constrained P may be singular.
        return self.constrain(updated, p, fallback=mean)

    def gating_distance(self, mean, covariance, measurements, only_position=False, metric="maha"):
        z = np.asarray(measurements, dtype=float)
        if z.size == 0:
            return np.empty(0)
        z = np.stack([self._measurement(row) for row in z])
        projected, cov = self.project(mean, covariance)
        if only_position:
            z, projected, cov = z[:, :2], projected[:2], cov[:2, :2]
        d = z - projected
        if metric == "gaussian":
            return np.sum(d * d, axis=1)
        if metric != "maha":
            raise ValueError("Invalid distance metric")
        whitened = np.linalg.solve(np.linalg.cholesky(cov), d.T)
        return np.sum(whitened**2, axis=0)
