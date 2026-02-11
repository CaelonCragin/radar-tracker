from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from src.models.dynamics import constant_velocity_F, process_noise_Q, propagate_truth
from src.models.radar import sample_measurement, h_range_bearing, jacobian_H_range_bearing
from src.tracking.ekf import EKF
from src.viz.plots import polar_to_xy


def main() -> None:
    rng = np.random.default_rng(7)

    # --- Scenario ---
    dt = 0.1
    steps = 300  # 30 seconds

    radar_xy = np.array([0.0, -1000.0])

    # Truth initial state: [px, py, vx, vy]
    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    # Noise parameters
    sigma_a = 1.0
    sigma_r = 5.0
    sigma_theta = np.deg2rad(0.5)

    # Model matrices
    F = constant_velocity_F(dt)
    Q = process_noise_Q(dt, sigma_a)
    R = np.diag([sigma_r**2, sigma_theta**2])

    # EKF initial guess (intentionally a bit off)
    x0 = np.array([100.0, -900.0, 40.0, 0.0], dtype=float)
    P0 = np.diag([1000.0, 1000.0, 100.0, 100.0])

    ekf = EKF(x0, P0, F, Q, R)

    truth = np.zeros((steps, 4), dtype=float)
    est = np.zeros((steps, 4), dtype=float)
    meas_xy = np.zeros((steps, 2), dtype=float)

    for k in range(steps):
        truth[k] = x_true

        # Measurement from truth
        z = sample_measurement(x_true, radar_xy, sigma_r, sigma_theta, rng)
        meas_xy[k] = polar_to_xy(z, radar_xy)

        # EKF predict + update
        ekf.predict()
        ekf.update(
            z,
            h_func=lambda x: h_range_bearing(x, radar_xy),
            H_func=lambda x: jacobian_H_range_bearing(x, radar_xy),
        )
        est[k] = ekf.x

        # Propagate truth
        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    # --- Plot ---
    plt.figure()
    plt.plot(truth[:, 0], truth[:, 1], label="Truth")
    plt.scatter(meas_xy[:, 0], meas_xy[:, 1], s=12, label="Measurements")
    plt.plot(est[:, 0], est[:, 1], label="EKF Estimate")
    plt.scatter([radar_xy[0]], [radar_xy[1]], marker="x", s=80, label="Radar")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Radar Tracking with EKF")
    plt.show()


if __name__ == "__main__":
    main()
