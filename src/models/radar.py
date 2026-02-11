from __future__ import annotations
import numpy as np


def wrap_angle_rad(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def h_range_bearing(x: np.ndarray, radar_xy: np.ndarray) -> np.ndarray:
    """
    Nonlinear radar measurement model:
      z = [range, bearing]
    """
    px, py = x[0], x[1]
    rx, ry = radar_xy[0], radar_xy[1]
    dx = px - rx
    dy = py - ry
    rng = np.sqrt(dx * dx + dy * dy)
    brg = np.arctan2(dy, dx)
    return np.array([rng, brg], dtype=float)


def sample_measurement(
    x_true: np.ndarray,
    radar_xy: np.ndarray,
    sigma_r: float,
    sigma_bearing_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate one noisy radar measurement from truth state.
    """
    z = h_range_bearing(x_true, radar_xy)
    noise = np.array(
        [rng.normal(0.0, sigma_r), rng.normal(0.0, sigma_bearing_rad)],
        dtype=float,
    )
    z_noisy = z + noise
    z_noisy[1] = wrap_angle_rad(z_noisy[1])
    return z_noisy


def jacobian_H_range_bearing(x: np.ndarray, radar_xy: np.ndarray) -> np.ndarray:
    """
    Jacobian of h(x) = [range, bearing] w.r.t state [px, py, vx, vy].

    h(x):
      range = sqrt((px-rx)^2 + (py-ry)^2)
      bearing = atan2(py-ry, px-rx)
    """
    px, py = x[0], x[1]
    rx, ry = radar_xy[0], radar_xy[1]
    dx = px - rx
    dy = py - ry

    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)

    # Avoid division by zero
    if r < 1e-6:
        r = 1e-6
        r2 = r * r

    H = np.zeros((2, 4), dtype=float)

    # d(range)/d(px, py)
    H[0, 0] = dx / r
    H[0, 1] = dy / r

    # d(bearing)/d(px, py)
    H[1, 0] = -dy / r2
    H[1, 1] = dx / r2

    # velocities do not directly affect this measurement model
    return H
