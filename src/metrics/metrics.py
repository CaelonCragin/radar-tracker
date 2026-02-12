from __future__ import annotations
import numpy as np


def position_rmse(truth_xy: np.ndarray, est_xy: np.ndarray) -> float:
    """
    RMSE over time for 2D position.
    """
    e = est_xy - truth_xy
    mse = np.mean(np.sum(e * e, axis=1))
    return float(np.sqrt(mse))


def per_step_position_error(truth_xy: np.ndarray, est_xy: np.ndarray) -> np.ndarray:
    """
    Euclidean error per step.
    """
    e = est_xy - truth_xy
    return np.sqrt(np.sum(e * e, axis=1))


def nis_value(y: np.ndarray, S: np.ndarray) -> float:
    """
    NIS = y^T S^{-1} y
    """
    return float(y.T @ np.linalg.inv(S) @ y)
