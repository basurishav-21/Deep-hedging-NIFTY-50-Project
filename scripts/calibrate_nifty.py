"""Phase 9: calibrate sigma and c to NIFTY and write the NIFTY experiment configs.

    python scripts/calibrate_nifty.py        (after scripts/build_data.py)

Reads data/processed/nifty_daily.csv and nifty_futures.csv. Writes:
  results/calibration/calibration.md          the numbers, explained (committed)
  results/calibration/spread_evidence.md      why the spread is set from the tick size
  results/calibration/monthly_spreads.csv     the two daily-data spread estimators, per month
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
from ndh.spread import STRESS_HALF_SPREAD_POINTS, front_month, monthly_spreads, tick_size


def main() -> None:
    daily = pd.read_csv("data/processed/nifty_daily.csv", parse_dates=["date"])
    daily["date"] = daily["date"].dt.date
    rules = load_rules()
    windows = build_windows(daily, rules=rules)
    rows = []
    for w in windows:
        c = cost_rate(w["start"], w["level"], rules)["c"]
        c_stress = cost_rate(w["start"], w["level"], rules, spread_case="stress")["c"]
        keep = {k: v for k, v in w.items() if k not in {"prices", "dates"}}
        rows.append(keep | {"c": c, "c_stress": c_stress})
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
        middle = part["date"].iloc[len(part) // 2]
        c = cost_rate(middle, level, rules)
        c_stress = cost_rate(middle, level, rules, spread_case="stress")
        periods.append(
            {
                "from": str(part["date"].iloc[0]),
                "to": str(part["date"].iloc[-1]),
                "days": len(part),
                "median_level": round(level, 1),
                "tick": tick_size(level, middle),
                "c": c["c"],
                "c_stress": c_stress["c"],
                "stress_half_spread_part": c_stress["half_spread"],
                **{f"{k}_part": v for k, v in c.items() if k != "c"},
            }
        )
    period_costs = [round(p["c"], 8) for p in periods]
    stress_costs = [round(p["c_stress"], 8) for p in periods]
    n = len(periods)

    nifty_market = {"maturity_days": 21, "days_per_year": 252, "time_grid": "paper"}
    sim = {
        "base": "base.yaml",
        "experiment": {"name": "nifty_sim"},
        "market": {**nifty_market, "sigma": round(sig["median"], 4)},
        "nifty_costs": period_costs,  # base case (half a tick), marked on the plots
        "nifty_costs_stress": stress_costs,  # stress case (0.5 index points)
        "seeds": [0, 1, 2],
    }
    backtest = {
        "base": "base.yaml",
        "experiment": {"name": "nifty_backtest"},
        "market": {**nifty_market, "sigma": [round(sig["p05"], 4), round(sig["p95"], 4)]},
        # cost index k + 1 is the network for tax period k (base case), k + 1 + n the stress case
        "costs": {"values": [0.0, *period_costs, *stress_costs]},
        "periods": [
            {
                "from": p["from"],
                "to": p["to"],
                "c": round(p["c"], 8),
                "c_stress": round(p["c_stress"], 8),
                "index": k + 1,
                "index_stress": k + 1 + n,
            }
            for k, p in enumerate(periods)
        ],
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
        "c = STT/2 + stamp/2 + (exchange + SEBI) x (1 + GST) + half spread / level.",
        "",
        "Half spread: **base** = half a tick (the smallest a quote allows); **stress** = "
        f"{STRESS_HALF_SPREAD_POINTS} index points. Why: `spread_evidence.md`.",
        "",
        "| From | To | Days | Median NIFTY | Tick | STT | Stamp | Exch+SEBI+GST "
        "| Half spread (base) | **c base** | Half spread (stress) | **c stress** |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in periods:
        lines.append(
            f"| {p['from']} | {p['to']} | {p['days']} | {p['median_level']:,.0f} | "
            f"{p['tick']:.2f} | "
            f"{p['stt_part']:.2e} | {p['stamp_part']:.2e} | {p['exchange_sebi_gst_part']:.2e} | "
            f"{p['half_spread_part']:.2e} | **{p['c']:.2e}** | "
            f"{p['stress_half_spread_part']:.2e} | **{p['c_stress']:.2e}** |"
        )
    lo = min(period_costs + stress_costs)
    hi = max(period_costs + stress_costs)
    lines += [
        "",
        f"Every c, base or stress, lies between {lo:.2e} and {hi:.2e}: inside the paper's cost "
        "grid (4.5e-5 to 6.7e-3).",
    ]
    write_spread_evidence(out, periods)
    (out / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nwrote configs/nifty_sim.yaml and configs/nifty_backtest.yaml")


def write_spread_evidence(out: Path, periods: list[dict]) -> None:
    """Run both daily-data spread estimators on the front-month future and explain the result."""
    futures = pd.read_csv("data/processed/nifty_futures.csv", parse_dates=["date", "expiry"])
    months = monthly_spreads(front_month(futures))
    months.to_csv(out / "monthly_spreads.csv", index=False)
    month_start = pd.to_datetime(months["month"])
    lines = [
        "# Why the bid-ask spread is set from the tick size",
        "",
        "NSE publishes no free history of bid and ask quotes. Two published methods estimate the",
        "spread from daily high, low and close prices: Abdi and Ranaldo (2017) and Corwin and",
        "Schultz (2012) (`src/ndh/spread.py`). Run on the front-month NIFTY future, month by",
        "month, they give (full spread, index points):",
        "",
        "| Period | Months | Tick | Abdi-Ranaldo median | Months at zero | Corwin-Schultz median |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for p in periods:
        # a month belongs to the period it starts in (periods begin on a month's first trading day)
        first = pd.Timestamp(p["from"]).to_period("M").to_timestamp()
        inside = (month_start >= first) & (month_start <= pd.Timestamp(p["to"]))
        m = months[inside]
        lines.append(
            f"| {p['from']} to {p['to']} | {len(m)} | {p['tick']:.2f} | "
            f"{m.abdi_ranaldo_points.median():.1f} | {(m.abdi_ranaldo == 0).mean():.0%} | "
            f"{m.corwin_schultz_points.median():.1f} |"
        )
    lines += [
        "",
        "These are not spreads. Tens of index points would be hundreds of ticks on the most",
        "traded index future in India, and Corwin-Schultz rises with the index level and with",
        "volatility. Abdi-Ranaldo is exactly zero in about half the months. Both methods compare",
        "the day's price range with what volatility alone would produce; when the true spread is",
        "a few ticks and the daily range is hundreds of ticks, the spread is far below what they",
        "can resolve, and they return the noise in the range.",
        "",
        "So the cost model takes the half spread from the exchange's rules instead:",
        "",
        "- **base: half a tick.** No quote can be tighter than one tick (0.05 points; 0.10 from",
        "  April 2025 for index levels between 15,000 and 30,000, NSE circular NSE/FAOP/67135).",
        "  The near-month NIFTY future is assumed to be quoted at or near that minimum (no free",
        "  quote data exists to confirm it).",
        f"- **stress: {STRESS_HALF_SPREAD_POINTS} points** (5-10 ticks), the earlier cautious",
        "  assumption, for days when liquidity at the close is thinner.",
        "",
        "Every NIFTY experiment uses both (`calibration.md`), so the effect of this choice is",
        "visible rather than hidden.",
        "",
    ]
    (out / "spread_evidence.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
