from __future__ import annotations
import numpy as np

from src.models.dynamics import propagate_truth
from src.models.radar import sample_measurement
from src.viz.plots import polar_to_xy, plot_truth_and_measurements


def main() -> None:
    rng = np.random.default_rng(7)

    # --- Scenario ---
    dt = 0.1
    steps = 300  # 30 seconds

    radar_xy = np.array([0.0, -1000.0])

    # Truth initial state: [px, py, vx, vy]
    x = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    # Noise parameters
    sigma_a = 1.0              # accel noise std (m/s^2)
    sigma_r = 5.0              # range noise std (m)
    sigma_theta_deg = 0.5
    sigma_theta = np.deg2rad(sigma_theta_deg)

    truth = np.zeros((steps, 4), dtype=float)
    meas_xy = np.zeros((steps, 2), dtype=float)

    for k in range(steps):
        truth[k] = x

        z = sample_measurement(x, radar_xy, sigma_r, sigma_theta, rng)
        meas_xy[k] = polar_to_xy(z, radar_xy)

        x = propagate_truth(x, dt, sigma_a, rng)

    truth_xy = truth[:, :2]
    plot_truth_and_measurements(truth_xy, meas_xy, radar_xy)


if __name__ == "__main__":
    main()
