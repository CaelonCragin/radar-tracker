from __future__ import annotations
import numpy as np


class EKF:
    def __init__(self, x0: np.ndarray, P0: np.ndarray, F: np.ndarray, Q: np.ndarray, R: np.ndarray):
        """
        Extended Kalman Filter for nonlinear measurements.

        x: state estimate
        P: state covariance
        F: state transition matrix
        Q: process noise covariance
        R: measurement noise covariance
        """
        self.x = x0.copy()
        self.P = P0.copy()
        self.F = F.copy()
        self.Q = Q.copy()
        self.R = R.copy()

    def predict(self) -> None:
        """Prediction step."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray, h_func, H_func) -> None:
        """
        Update step for measurement z with:
          h_func(x): predicted measurement
          H_func(x): Jacobian of h at x
        """
        z_pred = h_func(self.x)
        y = z - z_pred

        # Wrap bearing innovation (assumes bearing is 2nd element)
        if y.shape[0] >= 2:
            y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi

        H = H_func(self.x)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ H) @ self.P

    def predict_measurement(self, h_func, H_func) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (z_pred, S) for gating/association:
          z_pred = h(x_pred)
          S = H P H^T + R
        """
        z_pred = h_func(self.x)
        H = H_func(self.x)
        S = H @ self.P @ H.T + self.R
        return z_pred, S
