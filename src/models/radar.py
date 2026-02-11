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
