from __future__ import annotations
import numpy as np


def polar_to_xy(z_rb: np.ndarray, radar_xy: np.ndarray) -> np.ndarray:
    r = float(z_rb[0])
    th = float(z_rb[1])
    x = radar_xy[0] + r * np.cos(th)
    y = radar_xy[1] + r * np.sin(th)
    return np.array([x, y], dtype=float)


def init_from_two_measurements(
    z1: np.ndarray,
    z2: np.ndarray,
    radar_xy: np.ndarray,
    dt_eff: float,
) -> np.ndarray:
    """
    Initialize state [px, py, vx, vy] from two range/bearing measurements
    separated by dt_eff seconds.
    """
    p1 = polar_to_xy(z1, radar_xy)
    p2 = polar_to_xy(z2, radar_xy)
    v = (p2 - p1) / dt_eff
    return np.array([p2[0], p2[1], v[0], v[1]], dtype=float)


def choose_init_pair_two_scans(
    z_list_1: list[np.ndarray],
    z_list_2: list[np.ndarray],
    radar_xy: np.ndarray,
    dt_eff: float,
    v_prior: float = 60.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Pick a pair (z1 from scan1, z2 from scan2) that yields a plausible speed.
    Robust version: does NOT hard-fail on a max speed; it returns the "best" pair.

    Score balances closeness to v_prior and avoidance of absurd speeds.
    """
    if len(z_list_1) == 0 or len(z_list_2) == 0:
        return None

    best = None
    best_score = None

    for z1 in z_list_1:
        p1 = polar_to_xy(z1, radar_xy)
        for z2 in z_list_2:
            p2 = polar_to_xy(z2, radar_xy)
            v = np.linalg.norm((p2 - p1) / dt_eff)

            # Score: prefer speed near v_prior, lightly penalize high speed
            score = abs(v - v_prior) + 0.01 * v

            if best_score is None or score < best_score:
                best_score = score
                best = (z1, z2)

    return best
