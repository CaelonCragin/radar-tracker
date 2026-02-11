from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from src.models.dynamics import constant_velocity_F, process_noise_Q, propagate_truth
from src.models.radar import h_range_bearing, jacobian_H_range_bearing
from src.tracking.ekf import EKF
from src.tracking.association import nearest_neighbor_in_gate
from src.viz.plots import polar_to_xy
from src.sim.measurements import sample_measurement_set


def main() -> None:
    rng = np.random.default_rng(7)

    # --- Scenario ---
    dt = 0.1
    steps = 300

    radar_xy = np.array([0.0, -1000.0])

    # Truth initial state
    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    # Noise parameters
    sigma_a = 1.0
    sigma_r = 5.0
    sigma_theta = np.deg2rad(0.5)

    # Measurement set realism
    p_det = 0.90
    clutter_lambda = 3.0
    r_max = 6000.0
    bearing_min = np.deg2rad(-60.0)
    bearing_max = np.deg2rad(60.0)

    # Gate threshold (chi-square DOF=2). Use ~95% gate by default.
    # Common values: 5.99 (95%), 9.21 (99%)
    gate_threshold = 5.99

    # Model matrices
    F = constant_velocity_F(dt)
    Q = process_noise_Q(dt, sigma_a)
    R = np.diag([sigma_r**2, sigma_theta**2])

    # EKF initial guess
    x0 = np.array([100.0, -900.0, 40.0, 0.0], dtype=float)
    P0 = np.diag([1000.0, 1000.0, 100.0, 100.0])
    ekf = EKF(x0, P0, F, Q, R)

    truth = np.zeros((steps, 4), dtype=float)
    est = np.zeros((steps, 4), dtype=float)

    chosen_meas_xy = np.full((steps, 2), np.nan, dtype=float)  # chosen meas (if any)
    all_meas_xy = []  # list of arrays per step for plotting clutter

    updates_used = 0
    misses = 0
    false_updates = 0  # chosen measurement not the true detection (best-effort proxy)

    for k in range(steps):
        truth[k] = x_true

        # Generate measurement set (truth may be missing; clutter may exist)
        z_list = sample_measurement_set(
            x_true=x_true,
            radar_xy=radar_xy,
            sigma_r=sigma_r,
            sigma_theta=sigma_theta,
            rng=rng,
            p_det=p_det,
            clutter_lambda=clutter_lambda,
            r_max=r_max,
            bearing_min=bearing_min,
            bearing_max=bearing_max,
        )

        # Store all measurements (for visualization)
        if len(z_list) > 0:
            meas_xy_k = np.vstack([polar_to_xy(z, radar_xy) for z in z_list])
        else:
            meas_xy_k = np.zeros((0, 2), dtype=float)
        all_meas_xy.append(meas_xy_k)

        # EKF predict
        ekf.predict()

        # Predicted measurement + covariance for gating
        z_pred, S = ekf.predict_measurement(
            h_func=lambda x: h_range_bearing(x, radar_xy),
            H_func=lambda x: jacobian_H_range_bearing(x, radar_xy),
        )

        # Choose a measurement via nearest neighbor in gate
        z_best, d2_best = nearest_neighbor_in_gate(z_list, z_pred, S, gate_threshold)

        if z_best is not None:
            ekf.update(
                z_best,
                h_func=lambda x: h_range_bearing(x, radar_xy),
                H_func=lambda x: jacobian_H_range_bearing(x, radar_xy),
            )
            chosen_meas_xy[k] = polar_to_xy(z_best, radar_xy)
            updates_used += 1

            # crude proxy: if there are multiple measurements, selection could be clutter
            if len(z_list) > 1:
                false_updates += 1
        else:
            misses += 1

        est[k] = ekf.x

        # Propagate truth
        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    # --- Plot ---
    plt.figure()
    plt.plot(truth[:, 0], truth[:, 1], label="Truth")
    plt.plot(est[:, 0], est[:, 1], label="EKF Estimate")

    # Plot all measurements as faint scatter (clutter makes this messy; that’s the point)
    for meas_xy_k in all_meas_xy:
        if meas_xy_k.shape[0] > 0:
            plt.scatter(meas_xy_k[:, 0], meas_xy_k[:, 1], s=8)

    # Plot chosen measurements (ones used for update)
    plt.scatter(chosen_meas_xy[:, 0], chosen_meas_xy[:, 1], s=16, label="Chosen (NN+gate)")

    plt.scatter([radar_xy[0]], [radar_xy[1]], marker="x", s=80, label="Radar")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Radar Tracking: EKF + Gating + Nearest Neighbor Association")
    plt.show()

    print("=== Summary ===")
    print(f"Updates used: {updates_used}/{steps} ({updates_used/steps:.1%})")
    print(f"Missed updates (no measurement in gate): {misses}")
    print(f"Crude 'false update' proxy (len(z_list)>1): {false_updates}")


if __name__ == "__main__":
    main()
