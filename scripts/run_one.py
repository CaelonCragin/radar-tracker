from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from src.models.dynamics import constant_velocity_F, process_noise_Q, propagate_truth
from src.models.radar import h_range_bearing, jacobian_H_range_bearing
from src.tracking.ekf import EKF
from src.tracking.association import nearest_neighbor_in_gate
from src.sim.measurements import sample_measurement_set
from src.viz.plots import polar_to_xy as meas_to_xy

from src.tracking.initializer import choose_init_pair_two_scans, init_from_two_measurements
from src.metrics.metrics import position_rmse, per_step_position_error


def main() -> None:
    rng = np.random.default_rng(7)

    # --- Scenario ---
    dt = 0.1
    steps = 300
    radar_xy = np.array([0.0, -1000.0])

    # Truth initial state
    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    # --- Noise ---
    sigma_a = 1.0
    sigma_r = 5.0
    sigma_theta = np.deg2rad(2.0)

    # --- Measurement set realism ---
    p_det = 0.90
    clutter_lambda = 3.0
    r_max = 6000.0
    bearing_min = np.deg2rad(-120.0)
    bearing_max = np.deg2rad(120.0)

    # --- Gate ---
    gate_threshold = 30.0

    # --- Model matrices ---
    F = constant_velocity_F(dt)
    Q = process_noise_Q(dt, sigma_a)
    R = np.diag([sigma_r**2, sigma_theta**2])

    # --- Logs ---
    truth = np.zeros((steps, 4), dtype=float)
    est = np.zeros((steps, 4), dtype=float)
    chosen_meas_xy = np.full((steps, 2), np.nan, dtype=float)
    all_meas_xy = []

    # --- Track initialization: collect first two scans with measurements + their indices ---
    z_scan_1 = None
    z_scan_2 = None
    k1 = None
    k2 = None

    for k in range(steps):
        truth[k] = x_true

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

        # store all meas for visualization (init phase)
        if len(z_list) > 0:
            meas_xy_k = np.vstack([meas_to_xy(z, radar_xy) for z in z_list])
        else:
            meas_xy_k = np.zeros((0, 2), dtype=float)
        all_meas_xy.append(meas_xy_k)

        if z_scan_1 is None and len(z_list) > 0:
            z_scan_1 = z_list
            k1 = k
        elif z_scan_1 is not None and z_scan_2 is None and len(z_list) > 0:
            z_scan_2 = z_list
            k2 = k
            break

        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    if z_scan_1 is None or z_scan_2 is None or k1 is None or k2 is None:
        raise RuntimeError("Could not initialize: never got two scans with measurements.")

    dt_eff = (k2 - k1) * dt
    if dt_eff <= 0:
        dt_eff = dt

    pair = choose_init_pair_two_scans(z_scan_1, z_scan_2, radar_xy, dt_eff, v_prior=60.0)
    if pair is None:
        raise RuntimeError("Could not initialize: empty measurement lists.")

    z1, z2 = pair
    x0 = init_from_two_measurements(z1, z2, radar_xy, dt_eff)

    # Now we're initialized near the target; covariance can be moderate
    P0 = np.diag([2e4, 2e4, 5e3, 5e3])
    ekf = EKF(x0, P0, F, Q, R)

    # Rebuild truth from scratch for a clean full run
    rng = np.random.default_rng(7)
    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)
    all_meas_xy = []
    updates_used = 0
    misses = 0

    for k in range(steps):
        truth[k] = x_true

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

        if len(z_list) > 0:
            meas_xy_k = np.vstack([meas_to_xy(z, radar_xy) for z in z_list])
        else:
            meas_xy_k = np.zeros((0, 2), dtype=float)
        all_meas_xy.append(meas_xy_k)

        ekf.predict()

        z_pred, S = ekf.predict_measurement(
            h_func=lambda x: h_range_bearing(x, radar_xy),
            H_func=lambda x: jacobian_H_range_bearing(x, radar_xy),
        )

        z_best, _ = nearest_neighbor_in_gate(z_list, z_pred, S, gate_threshold)

        if z_best is not None:
            ekf.update(
                z_best,
                h_func=lambda x: h_range_bearing(x, radar_xy),
                H_func=lambda x: jacobian_H_range_bearing(x, radar_xy),
            )
            chosen_meas_xy[k] = meas_to_xy(z_best, radar_xy)
            updates_used += 1
        else:
            misses += 1

        est[k] = ekf.x
        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    # --- Metrics ---
    rmse = position_rmse(truth[:, :2], est[:, :2])
    print("=== Summary ===")
    print(f"Init used scans at k1={k1}, k2={k2}, dt_eff={dt_eff:.2f}s")
    print(f"Updates used: {updates_used}/{steps} ({updates_used/steps:.1%})")
    print(f"Missed updates: {misses}")
    print(f"Position RMSE: {rmse:.2f} m")

    # --- Plots ---
    plt.figure()
    plt.plot(truth[:, 0], truth[:, 1], label="Truth")
    plt.plot(est[:, 0], est[:, 1], label="EKF Estimate")

    for meas_xy_k in all_meas_xy:
        if meas_xy_k.shape[0] > 0:
            plt.scatter(meas_xy_k[:, 0], meas_xy_k[:, 1], s=8)

    plt.scatter(chosen_meas_xy[:, 0], chosen_meas_xy[:, 1], s=16, label="Chosen (NN+gate)")
    plt.scatter([radar_xy[0]], [radar_xy[1]], marker="x", s=80, label="Radar")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Radar Tracking: EKF + Init + Gating + NN Association")
    plt.show()

    err = per_step_position_error(truth[:, :2], est[:, :2])
    plt.figure()
    plt.plot(err, label="|pos error| (m)")
    plt.grid(True)
    plt.xlabel("time step")
    plt.ylabel("meters")
    plt.title("Position Error Over Time")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
