"""Steps 1.5-1.6: clean and cross-check the raw downloads, then build the backtest windows.

    python scripts/build_data.py

Reads data/raw/ (from scripts/download_data.py). Writes:
  data/processed/nifty_daily.csv, nifty_futures.csv, windows_21d.csv   (not committed)
  results/data/data_report.md, results/data/windows_summary.csv       (committed)
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from ndh.data.build import build, write_report
from ndh.data.windows import build_windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2010-01-01", type=dt.date.fromisoformat)
    parser.add_argument("--end", default="2026-11-27", type=dt.date.fromisoformat)
    args = parser.parse_args()

    processed, results = Path("data/processed"), Path("results/data")
    processed.mkdir(parents=True, exist_ok=True)
    daily, futures, checks = build(Path("data/raw"), args.start, args.end)
    daily.to_csv(processed / "nifty_daily.csv", index=False)
    futures.to_csv(processed / "nifty_futures.csv", index=False)
    write_report(checks, results / "data_report.md")

    windows = build_windows(daily, length=21, step=21)
    summary = pd.DataFrame(
        [{k: v for k, v in w.items() if k not in {"prices", "dates"}} for w in windows]
    )
    summary["final_price"] = [w["prices"][-1] for w in windows]
    summary.to_csv(results / "windows_summary.csv", index=False)
    paths = pd.DataFrame([w["prices"] for w in windows], index=summary["start"])
    paths.to_csv(processed / "windows_21d.csv")

    print(f"{checks['trading_days']:,} trading days, {checks['first_day']} to {checks['last_day']}")
    print(f"NIFTY sources: {checks['nifty_source_counts']}")
    print(f"{len(windows)} non-overlapping 21-day windows")
    print(f"large moves listed: {len(checks['large_moves'])}")
    print(f"lot-size mismatches: {len(checks['lot_size_mismatches'])}")
    print(f"report: {results / 'data_report.md'}")


if __name__ == "__main__":
    main()
