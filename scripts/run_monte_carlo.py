from __future__ import annotations
import numpy as np
import csv
from pathlib import Path

from src.models.dynamics import constant_velocity_F, process_noise_Q, propagate_truth
from src.models.radar import h_range_bearing, jacobian_H_range_bearing
from src.tracking.ekf import EKF
from src.tracking.association import nearest_neighbor_in_gate
from src.sim.measurements import sample_measurement_set
from src.tracking.initializer import choose_init_pair_two_scans, init_from_two_measurements
from src.metrics.metrics import position_rmse


def run_trial(seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)

    dt = 0.1
    steps = 300
    radar_xy = np.array([0.0, -1000.0])

    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    sigma_a = 1.0
    sigma_r = 5.0
    sigma_theta = np.deg2rad(2.0)

    p_det = 0.90
    clutter_lambda = 3.0
    r_max = 6000.0
    bearing_min = np.deg2rad(-120.0)
    bearing_max = np.deg2rad(120.0)

    gate_threshold = 30.0

    F = constant_velocity_F(dt)
    Q = process_noise_Q(dt, sigma_a)
    R = np.diag([sigma_r**2, sigma_theta**2])

    # --- Init: get first two scans with measurements + indices for dt_eff ---
    z1_list = None
    z2_list = None
    k1 = None
    k2 = None

    for k in range(60):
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
        if len(z_list) > 0 and z1_list is None:
            z1_list = z_list
            k1 = k
        elif len(z_list) > 0 and z1_list is not None and z2_list is None:
            z2_list = z_list
            k2 = k
            break

        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    if z1_list is None or z2_list is None or k1 is None or k2 is None:
        return float("inf"), 0.0, float("inf")

    dt_eff = (k2 - k1) * dt
    if dt_eff <= 0:
        dt_eff = dt

    pair = choose_init_pair_two_scans(z1_list, z2_list, radar_xy, dt_eff, v_prior=60.0)
    if pair is None:
        return float("inf"), 0.0, float("inf")

    z1, z2 = pair
    x0 = init_from_two_measurements(z1, z2, radar_xy, dt_eff)
    P0 = np.diag([2e4, 2e4, 5e3, 5e3])

    ekf = EKF(x0, P0, F, Q, R)

    # Reset sim for main run
    rng = np.random.default_rng(seed)
    x_true = np.array([0.0, 0.0, 50.0, 10.0], dtype=float)

    truth = np.zeros((steps, 4), dtype=float)
    est = np.zeros((steps, 4), dtype=float)

    updates = 0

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
            updates += 1

        est[k] = ekf.x
        x_true = propagate_truth(x_true, dt, sigma_a, rng)

    rmse = position_rmse(truth[:, :2], est[:, :2])
    update_rate = updates / steps
    return rmse, update_rate, dt_eff


def main() -> None:
    n = 200
    out_path = Path("outputs")
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "monte_carlo.csv"

    rows = []
    for i in range(n):
        seed = 1000 + i
        rmse, rate, dt_eff = run_trial(seed=seed)
        rows.append((seed, rmse, rate, dt_eff))

    # Save CSV
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "rmse_m", "update_rate", "dt_eff_s"])
        w.writerows(rows)

    rmses = np.array([r[1] for r in rows], dtype=float)
    rates = np.array([r[2] for r in rows], dtype=float)

    finite = np.isfinite(rmses)
    rmses_ok = rmses[finite]
    rates_ok = rates[finite]

    print("=== Monte Carlo Summary ===")
    print(f"Trials: {n}")
    print(f"Init failures: {np.sum(~finite)}")
    print(f"RMSE mean: {np.mean(rmses_ok):.2f} m")
    print(f"RMSE std:  {np.std(rmses_ok):.2f} m")
    print(f"Update rate mean: {np.mean(rates_ok):.1%}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
