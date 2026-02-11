from __future__ import annotations
import numpy as np

from src.models.radar import sample_measurement


def sample_clutter_measurements(
    rng: np.random.Generator,
    n_clutter: int,
    r_max: float,
    bearing_min: float,
    bearing_max: float,
) -> list[np.ndarray]:
    """
    Uniform clutter in polar space over [0, r_max] x [bearing_min, bearing_max].
    """
    zs: list[np.ndarray] = []
    for _ in range(n_clutter):
        r = rng.uniform(0.0, r_max)
        th = rng.uniform(bearing_min, bearing_max)
        zs.append(np.array([r, th], dtype=float))
    return zs


def sample_measurement_set(
    x_true: np.ndarray,
    radar_xy: np.ndarray,
    sigma_r: float,
    sigma_theta: float,
    rng: np.random.Generator,
    p_det: float,
    clutter_lambda: float,
    r_max: float,
    bearing_min: float,
    bearing_max: float,
) -> list[np.ndarray]:
    """
    Returns a list of measurements for one radar scan:
      - True measurement included with prob p_det
      - Poisson clutter count with mean clutter_lambda
    """
    zs: list[np.ndarray] = []

    # True detection
    if rng.uniform(0.0, 1.0) < p_det:
        zs.append(sample_measurement(x_true, radar_xy, sigma_r, sigma_theta, rng))

    # Clutter count
    n_clutter = int(rng.poisson(clutter_lambda))
    zs.extend(sample_clutter_measurements(rng, n_clutter, r_max, bearing_min, bearing_max))

    return zs
