"""Step 1.5: combine, cross-check and clean the raw files into the series the project uses.

Outputs (in data/processed/, not committed):
  nifty_daily.csv    date, NIFTY close (+ which source), India VIX close, and the raw values
                     from every source for audit
  nifty_futures.csv  every NIFTY index-futures contract on every day (old format until
                     4 Jul 2024, UDiFF from 5 Jul 2024)

and a data-quality report (in results/data/, committed): coverage, source agreement, the
old/UDiFF overlap check, lot sizes vs the rules file, and every daily move above 5%.

Rules (documented in docs/01-data.md):
* trading calendar = days with an NSE F&O file or an NSE index-close file (the exchange's own
  records; NSE's archive misses a few F&O files, e.g. 30 Mar 2021, whose index file exists).
  Days only Yahoo has are listed for review, not added;
* NIFTY / VIX close: NSE's index file where it exists, otherwise Yahoo Finance;
* nothing is deleted automatically: suspicious values are listed for a human to check.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ndh.data.parsers import parse_index_close, parse_yahoo_csv
from ndh.data.rules import load_rules, rule_on
from ndh.data.sources import UDIFF_START

LARGE_MOVE = 0.05  # |daily log return| above this is listed for checking
AGREE_TOL = 1e-4  # sources "agree" if they differ by less than 0.01%


def _read_daily_folder(folder: Path) -> list[tuple[dt.date, Path]]:
    if not folder.exists():
        return []
    return sorted(
        (dt.date.fromisoformat(p.stem), p) for p in folder.glob("*.csv") if p.stem[:4].isdigit()
    )


def load_futures(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """All NIFTY futures rows; also returns the old-format rows of the overlap day."""
    frames, overlap_old = [], None
    for d, path in _read_daily_folder(raw / "fo_old"):
        df = pd.read_csv(path, parse_dates=["date", "expiry"])
        if d >= UDIFF_START:
            overlap_old = df  # same day exists in UDiFF: keep for the overlap check only
            continue
        frames.append(df)
    for _, path in _read_daily_folder(raw / "fo_udiff"):
        frames.append(pd.read_csv(path, parse_dates=["date", "expiry"]))
    futures = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(futures):
        futures["date"] = futures["date"].dt.date
        futures["expiry"] = futures["expiry"].dt.date
        futures = futures.sort_values(["date", "expiry"]).reset_index(drop=True)
    return futures, overlap_old


def front_month(futures: pd.DataFrame) -> pd.DataFrame:
    """The nearest-expiry contract on each day (expiring on or after that day)."""
    live = futures[futures["expiry"] >= futures["date"]]
    return live.sort_values(["date", "expiry"]).groupby("date", as_index=False).first()


def load_nse_index(raw: Path) -> pd.DataFrame:
    rows = []
    for d, path in _read_daily_folder(raw / "index_close"):
        parsed = parse_index_close(path.read_bytes())
        rows.append(
            {
                "date": d,
                "nse_nifty": parsed.get("nifty", {}).get("close", np.nan),
                "nse_vix": parsed.get("vix", {}).get("close", np.nan),
                "file_date_ok": all(v["date"] == d for v in parsed.values()),
            }
        )
    return pd.DataFrame(rows, columns=["date", "nse_nifty", "nse_vix", "file_date_ok"])


def build(raw: Path, start: dt.date, end: dt.date) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (daily table, futures table, check results)."""
    raw = Path(raw)
    futures, overlap_old = load_futures(raw)
    futures = futures[(futures["date"] >= start) & (futures["date"] <= end)]
    nse_index = load_nse_index(raw)
    nse_index = nse_index[(nse_index["date"] >= start) & (nse_index["date"] <= end)]
    fo_days = set(futures["date"])
    calendar = sorted(fo_days | set(nse_index["date"]))

    daily = pd.DataFrame({"date": calendar})
    daily = daily.merge(nse_index, on="date", how="left")
    yahoo = {}
    for name in ["nifty", "vix"]:
        path = raw / "yahoo" / f"{name}.csv"
        yahoo[name] = parse_yahoo_csv(path) if path.exists() else pd.Series(dtype=float)
        daily[f"yahoo_{name}"] = daily["date"].map(yahoo[name])
    fm = front_month(futures)
    daily = daily.merge(
        fm[["date", "underlying", "lot_size", "expiry", "close"]].rename(
            columns={
                "underlying": "udiff_nifty",
                "lot_size": "udiff_lot_size",
                "expiry": "front_expiry",
                "close": "front_future",
            }
        ),
        on="date",
        how="left",
    )
    for name in ["nifty", "vix"]:
        nse, yho = daily[f"nse_{name}"], daily[f"yahoo_{name}"]
        daily[name] = nse.where(nse.notna(), yho)
        daily[f"{name}_source"] = np.select([nse.notna(), yho.notna()], ["nse", "yahoo"], "missing")
    daily["log_return"] = np.log(daily["nifty"]).diff()

    checks = run_checks(daily, futures, overlap_old, yahoo, calendar)
    checks["days_without_fo_file"] = [str(d) for d in calendar if d not in fo_days]
    return daily, futures.reset_index(drop=True), checks


def _agreement(a: pd.Series, b: pd.Series, dates: pd.Series) -> dict:
    both = a.notna() & b.notna()
    rel = ((a - b).abs() / b)[both]
    if not len(rel):
        return {"days": 0}
    worst = rel.idxmax()
    return {
        "days": int(both.sum()),
        "agree_within_0.01pct": int((rel < AGREE_TOL).sum()),
        "median_rel_diff": float(rel.median()),
        "max_rel_diff": float(rel.max()),
        "worst_day": str(dates[worst]),
    }


def run_checks(daily, futures, overlap_old, yahoo, calendar) -> dict:
    rules = load_rules()
    checks: dict = {
        "trading_days": len(calendar),
        "first_day": str(calendar[0]) if calendar else None,
        "last_day": str(calendar[-1]) if calendar else None,
        "nifty_source_counts": daily["nifty_source"].value_counts().to_dict(),
        "vix_source_counts": daily["vix_source"].value_counts().to_dict(),
        "nse_vs_yahoo_nifty": _agreement(daily["nse_nifty"], daily["yahoo_nifty"], daily["date"]),
        "nse_vs_yahoo_vix": _agreement(daily["nse_vix"], daily["yahoo_vix"], daily["date"]),
        "nse_vs_udiff_nifty": _agreement(daily["nse_nifty"], daily["udiff_nifty"], daily["date"]),
        "index_file_date_mismatches": int((daily["file_date_ok"] == False).sum()),  # noqa: E712
    }
    yahoo_extra = sorted(set(yahoo["nifty"].index) - set(calendar)) if len(yahoo["nifty"]) else []
    in_window = [d for d in yahoo_extra if calendar and calendar[0] <= d <= calendar[-1]]
    checks["yahoo_days_not_trading_days"] = [str(d) for d in in_window]

    if overlap_old is not None:
        day = overlap_old["date"].iloc[0]
        new = futures[futures["date"] == pd.Timestamp(day).date()].set_index("expiry")
        old = overlap_old.assign(expiry=overlap_old["expiry"].dt.date).set_index("expiry")
        cols = ["close", "settle", "contracts", "open_interest"]
        common = old.index.intersection(new.index)
        diff = (old.loc[common, cols] - new.loc[common, cols]).abs().to_numpy().max()
        checks["old_vs_udiff_overlap"] = {
            "day": str(pd.Timestamp(day).date()),
            "contracts_compared": len(common),
            "max_abs_difference": float(diff) if len(common) else math.nan,
        }

    lots = daily.dropna(subset=["udiff_lot_size"])
    mismatches = [
        {
            "date": str(r.date),
            "udiff": int(r.udiff_lot_size),
            "rules": rule_on(rules, "nifty_lot_size", r.date),
        }
        for r in lots.itertuples()
        if int(r.udiff_lot_size) != rule_on(rules, "nifty_lot_size", r.date)
    ]
    checks["lot_size_days_checked"] = len(lots)
    checks["lot_size_mismatches"] = mismatches

    big = daily[daily["log_return"].abs() > LARGE_MOVE]
    checks["large_moves"] = [
        {"date": str(r.date), "log_return": round(float(r.log_return), 4), "close": float(r.nifty)}
        for r in big.itertuples()
    ]
    checks["missing_nifty_days"] = [str(d) for d in daily.loc[daily["nifty"].isna(), "date"]]
    return checks


def write_report(checks: dict, path: Path) -> None:
    """Human-readable data-quality report (committed to results/data/)."""

    def agreement_line(name: str, a: dict) -> str:
        if not a.get("days"):
            return f"| {name} | 0 | | | |"
        return (
            f"| {name} | {a['days']:,} | {a['agree_within_0.01pct']:,} | "
            f"{a['median_rel_diff']:.2e} | {a['max_rel_diff']:.2e} ({a['worst_day']}) |"
        )

    lines = [
        "# NIFTY data-quality report",
        "",
        f"Generated by `scripts/build_data.py`. Trading days: **{checks['trading_days']:,}**, "
        f"{checks['first_day']} to {checks['last_day']}.",
        "",
        "## Where each close comes from",
        "",
        f"- NIFTY 50: {checks['nifty_source_counts']}",
        f"- India VIX: {checks['vix_source_counts']}",
        "",
        "## Do independent sources agree?",
        "",
        "| Comparison | Days | Within 0.01% | Median gap | Largest gap (day) |",
        "| --- | --- | --- | --- | --- |",
        agreement_line("NIFTY: NSE index file vs Yahoo", checks["nse_vs_yahoo_nifty"]),
        agreement_line("NIFTY: NSE index file vs UDiFF spot", checks["nse_vs_udiff_nifty"]),
        agreement_line("India VIX: NSE vs Yahoo", checks["nse_vs_yahoo_vix"]),
        "",
    ]
    if "old_vs_udiff_overlap" in checks:
        o = checks["old_vs_udiff_overlap"]
        lines += [
            "## Old vs new F&O file format",
            "",
            f"On {o['day']} both formats exist: {o['contracts_compared']} NIFTY futures compared, "
            "largest difference in close/settle/contracts/open interest = "
            f"{o['max_abs_difference']}.",
            "",
        ]
    lines += [
        "## Lot size: NSE files vs configs/market_rules.yaml",
        "",
        f"Days checked (UDiFF era): {checks['lot_size_days_checked']:,}. "
        f"Mismatches: {len(checks['lot_size_mismatches'])}.",
    ]
    for m in checks["lot_size_mismatches"][:20]:
        lines.append(f"- {m['date']}: NSE file {m['udiff']}, rules file {m['rules']}")
    no_fo = checks.get("days_without_fo_file", [])
    lines += [
        "",
        "## Other checks",
        "",
        f"- Index files whose internal date differs from their file name: "
        f"{checks['index_file_date_mismatches']}",
        f"- Trading days with no NIFTY close from any source: {len(checks['missing_nifty_days'])} "
        f"{checks['missing_nifty_days'][:10]}",
        f"- Trading days with an NSE index file but no F&O file (no futures price that day): "
        f"{len(no_fo)} {no_fo[:10]}",
        f"- Days only Yahoo has (no NSE file of either kind; not added, check by hand): "
        f"{len(checks['yahoo_days_not_trading_days'])} "
        f"{checks['yahoo_days_not_trading_days'][:10]}",
        "",
        f"## Daily moves larger than {LARGE_MOVE:.0%} (listed, not removed)",
        "",
        "| Date | Log return | Close |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| {m['date']} | {m['log_return']:+.4f} | {m['close']:,.2f} |"
        for m in checks["large_moves"]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
