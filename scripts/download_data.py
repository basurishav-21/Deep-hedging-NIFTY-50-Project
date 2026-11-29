"""Steps 1.1-1.3: download the NIFTY data window from NSE and Yahoo Finance (resumable).

    python scripts/download_data.py                      # the full window, 2010-01-01 to 2026-11-27
    python scripts/download_data.py --end 2010-03-31     # a short trial

Safe to stop (Ctrl+C) and rerun: finished days are skipped. Expect roughly an hour for the
full window; most of it is the deliberate pause between requests to NSE's server.
Writes to data/raw/ (ignored by Git).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from tqdm import tqdm

from ndh.data.sources import (
    OLD_FO_END,
    UDIFF_START,
    DailyStore,
    download_daily,
    download_yahoo,
    find_first_available,
    http_fetcher,
    index_close_url,
    weekdays,
)

RAW = Path("data/raw")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2010-01-01", type=dt.date.fromisoformat)
    parser.add_argument("--end", default="2026-11-27", type=dt.date.fromisoformat)
    parser.add_argument("--pause", default=0.25, type=float, help="seconds between requests")
    args = parser.parse_args()
    fetch = http_fetcher(pause=args.pause)

    def bar(desc):
        return lambda days: tqdm(days, desc=desc, unit="day")

    summary = {}
    print("Yahoo Finance (NIFTY 50, India VIX) ...")
    summary["yahoo_rows"] = download_yahoo(
        RAW / "yahoo", args.start - dt.timedelta(days=150), args.end
    )

    old_days = weekdays(args.start, min(args.end, OLD_FO_END))
    summary["fo_old"] = download_daily(
        "fo_old", old_days, DailyStore(RAW / "fo_old"), fetch, bar("F&O old format")
    )
    if args.end >= UDIFF_START:
        new_days = weekdays(max(args.start, UDIFF_START), args.end)
        summary["fo_udiff"] = download_daily(
            "fo_udiff", new_days, DailyStore(RAW / "fo_udiff"), fetch, bar("F&O UDiFF format")
        )

    start_file = RAW / "index_close" / "first_available.txt"
    if start_file.exists():
        first = dt.date.fromisoformat(start_file.read_text().strip())
    else:
        print("Finding where NSE's daily index files begin ...")
        first = find_first_available(index_close_url, fetch, args.start, args.end)
        start_file.parent.mkdir(parents=True, exist_ok=True)
        start_file.write_text(first.isoformat() if first else "none")
    print(f"NSE index files start: {first}")
    summary["index_files_start"] = str(first)
    if first:
        idx_days = weekdays(max(args.start, first), args.end)
        summary["index_close"] = download_daily(
            "index_close", idx_days, DailyStore(RAW / "index_close"), fetch, bar("NSE index closes")
        )

    print(json.dumps(summary, indent=1, default=str))
    errors = sum(v.get("errors", 0) for v in summary.values() if isinstance(v, dict))
    if errors:
        print(f"\n{errors} downloads failed (network). Run the same command again to retry them.")
    unreadable = sum(v.get("parse_errors", 0) for v in summary.values() if isinstance(v, dict))
    if unreadable:
        print(f"\n{unreadable} files could not be parsed; see data/raw/*/unparsed/errors.txt")


if __name__ == "__main__":
    main()
