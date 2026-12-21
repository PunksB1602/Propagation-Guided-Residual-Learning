from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wallpath_pi.utils.plotter import plot_region_bars


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot LOS/NLOS/high-wall RMSE bars from a WallPath-PI run.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--sparse_rate", type=float, default=None)
    args = parser.parse_args()
    out = plot_region_bars(args.run_dir / "per_sample_metrics.csv", args.run_dir / "plots" / "region_bars", sparse_rate=args.sparse_rate)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
