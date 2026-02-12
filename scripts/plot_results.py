from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path


def main() -> None:
    csv_path = Path("outputs/monte_carlo.csv")
    if not csv_path.exists():
        raise RuntimeError("outputs/monte_carlo.csv not found. Run run_monte_carlo.py first.")

    seeds = []
    status = []
    rmse = []
    update_rate = []

    with csv_path.open("r") as f:
        r = csv.DictReader(f)
        for row in r:
            seeds.append(int(row["seed"]))
            status.append(row["status"])
            rmse.append(float(row["rmse_m"]))
            update_rate.append(float(row["update_rate"]))

    status = np.array(status)
    rmse = np.array(rmse, dtype=float)

    ok = status == "OK"
    lost = status == "LOST"
    init_fail = status == "INIT_FAIL"

    # --- Figure ---
    plt.figure(figsize=(10, 4))

    # Left: RMSE histogram (OK only)
    plt.subplot(1, 2, 1)
    rmse_ok = rmse[ok]
    plt.hist(rmse_ok, bins=20)
    plt.xlabel("RMSE (m)")
    plt.ylabel("Count")
    plt.title("RMSE Distribution (OK Trials)")

    # Right: Status counts
    plt.subplot(1, 2, 2)
    labels = ["OK", "LOST", "INIT_FAIL"]
    counts = [np.sum(ok), np.sum(lost), np.sum(init_fail)]
    plt.bar(labels, counts)
    plt.ylabel("Count")
    plt.title("Trial Outcomes")

    plt.tight_layout()

    out_path = Path("outputs") / "results_summary.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved figure: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
