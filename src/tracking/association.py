from __future__ import annotations
import numpy as np

from src.tracking.gating import innovation, nis, in_gate


def nearest_neighbor_in_gate(
    z_list: list[np.ndarray],
    z_pred: np.ndarray,
    S: np.ndarray,
    gate_threshold: float,
) -> tuple[np.ndarray | None, float | None]:
    """
    Pick the measurement with smallest NIS among those inside the gate.
    Returns (z_best, d2_best). If none in gate, returns (None, None).
    """
    best_z = None
    best_d2 = None

    for z in z_list:
        y = innovation(z, z_pred)
        d2 = nis(y, S)
        if d2 <= gate_threshold:
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_z = z

    return best_z, best_d2
