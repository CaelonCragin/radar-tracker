from __future__ import annotations
import numpy as np


def wrap_angle_rad(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def innovation(z: np.ndarray, z_pred: np.ndarray) -> np.ndarray:
    """
    Innovation y = z - z_pred with angle wrap on bearing (index 1).
    """
    y = z - z_pred
    if y.shape[0] >= 2:
        y[1] = wrap_angle_rad(y[1])
    return y


def nis(y: np.ndarray, S: np.ndarray) -> float:
    """
    Normalized Innovation Squared: d^2 = y^T S^{-1} y
    """
    return float(y.T @ np.linalg.inv(S) @ y)


def in_gate(y: np.ndarray, S: np.ndarray, gate_threshold: float) -> bool:
    """
    Returns True if measurement is inside chi-square gate.
    """
    return nis(y, S) <= gate_threshold
