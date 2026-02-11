from __future__ import annotations
import numpy as np


def constant_velocity_F(dt: float) -> np.ndarray:
    """
    State x = [px, py, vx, vy]^T
    Discrete-time constant velocity transition matrix.
    """
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def process_noise_Q(dt: float, sigma_a: float) -> np.ndarray:
    """
    White acceleration noise model (continuous accel noise integrated to discrete).
    sigma_a is std dev of acceleration noise in m/s^2.
    """
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2

    q = sigma_a**2
    return q * np.array(
        [
            [dt4 / 4, 0.0, dt3 / 2, 0.0],
            [0.0, dt4 / 4, 0.0, dt3 / 2],
            [dt3 / 2, 0.0, dt2, 0.0],
            [0.0, dt3 / 2, 0.0, dt2],
        ],
        dtype=float,
    )


def propagate_truth(x: np.ndarray, dt: float, sigma_a: float, rng: np.random.Generator) -> np.ndarray:
    """
    Propagate truth state one step with process noise.
    """
    F = constant_velocity_F(dt)
    Q = process_noise_Q(dt, sigma_a)
    w = rng.multivariate_normal(mean=np.zeros(4), cov=Q)
    return F @ x + w
