
## Results (Monte Carlo)

This project simulates a 2D radar producing noisy range/bearing measurements with missed detections and Poisson clutter. A single-target EKF tracker performs prediction and measurement updates using chi-square gating and nearest-neighbor association. Track initialization is performed from two detection scans by converting range/bearing to Cartesian coordinates and estimating velocity from finite differences.

### How to reproduce

Run a single scenario (plots truth, estimate, clutter, chosen updates, and error over time):

```bash
PYTHONPATH=. python scripts/run_one.py

cat >> README.md << 'EOF'

## Results (Monte Carlo)

This project simulates a 2D radar producing noisy range/bearing measurements with missed detections and Poisson clutter. A single-target EKF tracker performs prediction and measurement updates using chi-square gating and nearest-neighbor association. Track initialization is performed from two detection scans by converting range/bearing to Cartesian coordinates and estimating velocity from finite differences.

### How to reproduce

Run a single scenario (plots truth, estimate, clutter, chosen updates, and error over time):

```bash
PYTHONPATH=. python scripts/run_one.py

git add README.md
git commit -m "Document Monte Carlo reproduction and results methodology"


cat > scripts/plot_results.py << 'EOF'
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
