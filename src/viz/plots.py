from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def polar_to_xy(z_rb: np.ndarray, radar_xy: np.ndarray) -> np.ndarray:
    """
    Convert [range, bearing] to a Cartesian point (for visualization only).
    """
    r = z_rb[0]
    th = z_rb[1]
    x = radar_xy[0] + r * np.cos(th)
    y = radar_xy[1] + r * np.sin(th)
    return np.array([x, y], dtype=float)


def plot_truth_and_measurements(truth_xy: np.ndarray, meas_xy: np.ndarray, radar_xy: np.ndarray) -> None:
    plt.figure()
    plt.plot(truth_xy[:, 0], truth_xy[:, 1], label="Truth")
    plt.scatter(meas_xy[:, 0], meas_xy[:, 1], s=12, label="Radar meas (converted)")
    plt.scatter([radar_xy[0]], [radar_xy[1]], marker="x", s=80, label="Radar")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Truth vs Radar Measurements (range/bearing)")
    plt.show()
