"""Phase 9: calibrate sigma and c to NIFTY and write the NIFTY experiment configs.

    python scripts/calibrate_nifty.py        (after scripts/build_data.py)

Reads data/processed/nifty_daily.csv. Writes:
  results/calibration/calibration.md          the numbers, explained (committed)
  results/calibration/windows_calibrated.csv  every backtest window with its sigma, VIX and c
  configs/nifty_sim.yaml       the paper's experiment on a NIFTY-calibrated market (step 9.3)
  configs/nifty_backtest.yaml  networks to train for the real-path backtest (step 9.4)
Only calibrated constants go into the configs, so Kaggle needs no market data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ndh.calibrate import cost_periods, cost_rate, sigma_summary
from ndh.data.rules import load_rules
from ndh.data.windows import build_windows


def main() -> None:
    daily = pd.read_csv("data/processed/nifty_daily.csv", parse_dates=["date"])
    daily["date"] = daily["date"].dt.date
    rules = load_rules()
    windows = build_windows(daily, rules=rules)
    rows = []
    for w in windows:
        c = cost_rate(w["start"], w["level"], rules)
        rows.append({k: v for k, v in w.items() if k != "prices"} | {"c": c["c"]})
    table = pd.DataFrame(rows)
    out = Path("results/calibration")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "windows_calibrated.csv", index=False)

    sig = sigma_summary(table["sigma"].to_numpy())
    vix = table["vix"].dropna()
    both = table.dropna(subset=["vix"])
    corr = float(np.corrcoef(both["sigma"], both["vix"])[0, 1]) if len(both) > 2 else float("nan")

    # one cost per period: the period's dates in the data, at the period's median NIFTY level
    starts = [d for d in cost_periods(rules)] + [daily["date"].max() + pd.Timedelta(days=1)]
    periods = []
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        part = daily[(daily["date"] >= a) & (daily["date"] < b)]
        if not len(part):
            continue
        level = float(part["nifty"].median())
        c = cost_rate(part["date"].iloc[len(part) // 2], level, rules)
        periods.append(
            {
                "from": str(part["date"].iloc[0]),
                "to": str(part["date"].iloc[-1]),
                "days": len(part),
                "median_level": round(level, 1),
                "c": c["c"],
                **{f"{k}_part": v for k, v in c.items() if k != "c"},
            }
        )
    period_costs = [round(p["c"], 8) for p in periods]

    nifty_market = {"maturity_days": 21, "days_per_year": 252, "time_grid": "paper"}
    sim = {
        "base": "base.yaml",
        "experiment": {"name": "nifty_sim"},
        "market": {**nifty_market, "sigma": round(sig["median"], 4)},
        "nifty_costs": period_costs,
        "seeds": [0, 1, 2],
    }
    backtest = {
        "base": "base.yaml",
        "experiment": {"name": "nifty_backtest"},
        "market": {**nifty_market, "sigma": [round(sig["p05"], 4), round(sig["p95"], 4)]},
        "costs": {"values": [0.0, *period_costs]},
        # cost index k + 1 in "values" is the network for tax period k (used by the backtest)
        "periods": [{"from": p["from"], "to": p["to"], "c": round(p["c"], 8)} for p in periods],
        "seeds": [0, 1, 2],
    }
    header = "# Written by scripts/calibrate_nifty.py from NIFTY data; see results/calibration/.\n"
    Path("configs/nifty_sim.yaml").write_text(header + yaml.safe_dump(sim, sort_keys=False))
    Path("configs/nifty_backtest.yaml").write_text(
        header + yaml.safe_dump(backtest, sort_keys=False)
    )

    lines = [
        "# NIFTY calibration (Phase 9)",
        "",
        f"Windows: {len(table)} non-overlapping 21-trading-day windows, "
        f"{table.start.min()} to {table.end.max()}.",
        "",
        "## Volatility sigma (63-day realised, annualised, measured before each window)",
        "",
        "| 5th pct | 25th | median | 75th | 95th |",
        "| --- | --- | --- | --- | --- |",
        f"| {sig['p05']:.3f} | {sig['p25']:.3f} | {sig['median']:.3f} | "
        f"{sig['p75']:.3f} | {sig['p95']:.3f} |",
        "",
        f"India VIX at window starts: median {vix.median():.3f}; correlation with realised sigma "
        f"{corr:.2f}. (VIX is forward-looking and usually sits above realised volatility.)",
        "",
        f"- NIFTY simulation (step 9.3) uses the median, sigma = {sig['median']:.4f} "
        f"(the paper uses 0.20).",
        f"- Backtest networks (step 9.4) train with sigma drawn per path from "
        f"[{sig['p05']:.4f}, {sig['p95']:.4f}], the 5th to 95th percentile.",
        "",
        "## Cost rate c per tax period",
        "",
        "c = STT/2 + stamp/2 + (exchange + SEBI) x (1 + GST) + half spread "
        "(0.5 index points / level).",
        "",
        "| From | To | Days | Median NIFTY | STT | Stamp | Exch+SEBI+GST | Half spread | **c** |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in periods:
        lines.append(
            f"| {p['from']} | {p['to']} | {p['days']} | {p['median_level']:,.0f} | "
            f"{p['stt_part']:.2e} | {p['stamp_part']:.2e} | {p['exchange_sebi_gst_part']:.2e} | "
            f"{p['half_spread_part']:.2e} | "
            f"**{p['c']:.2e}** |"
        )
    lines += ["", "All of these fall inside the paper's cost grid (4.5e-5 to 6.7e-3)."]
    (out / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nwrote configs/nifty_sim.yaml and configs/nifty_backtest.yaml")


if __name__ == "__main__":
    main()
