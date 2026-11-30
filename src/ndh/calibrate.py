"""Phase 9: calibrate the paper's two market inputs to NIFTY 50.

* sigma (Eq. 1): from the realised volatility of each historical window's look-back
  (ndh.data.windows), cross-checked with India VIX.
* c (Eq. 2): the proportional cost of trading NIFTY futures, built from its parts for the
  date in question (configs/market_rules.yaml) plus half the bid-ask spread:

      c = STT_sell / 2 + stamp_buy / 2 + (exchange + SEBI) * (1 + GST) + half_spread

  The half spread has two cases (ndh.spread.half_spread_points): "base", half a tick, the
  smallest possible; and "stress", 0.5 index points. Every NIFTY result is reported for both.

  The paper charges the same rate on buys and sells (Eq. 2), so taxes levied on one side
  only (STT on sells, stamp duty on buys) are averaged over the two sides. The flat
  brokerage per order (about Rs 20) is not proportional to the traded value, so it falls
  outside the paper's cost model and is left out (assumption recorded in docs/09).
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from ndh.data.rules import load_rules, rule_on
from ndh.spread import half_spread_points as case_half_spread


def cost_rate(
    day: dt.date,
    level: float,
    rules: dict | None = None,
    spread_case: str = "base",
    half_spread_points: float | None = None,
) -> dict[str, float]:
    """The cost rate c (a fraction, as in Eq. 2) on ``day`` at NIFTY ``level``, with its parts.

    The half spread comes from ``spread_case`` unless ``half_spread_points`` gives it directly.
    """
    rules = rules or load_rules()
    if half_spread_points is None:
        half_spread_points = case_half_spread(day, level, spread_case)
    pct = {
        "stt": rule_on(rules, "stt_futures_sell", day) / 2,
        "stamp": rule_on(rules, "stamp_duty_futures_buy", day) / 2,
        "exchange_sebi_gst": (
            rule_on(rules, "exchange_txn_futures", day) + rule_on(rules, "sebi_fee", day)
        )
        * (1 + rule_on(rules, "gst_on_charges", day) / 100),
        "half_spread": 100 * half_spread_points / level,
    }
    parts = {k: v / 100 for k, v in pct.items()}  # percent -> fraction
    parts["c"] = sum(parts.values())
    return parts


def cost_periods(rules: dict | None = None) -> list[dt.date]:
    """Dates on which any cost component changed (each starts a new cost period)."""
    rules = rules or load_rules()
    names = [
        "stt_futures_sell",
        "stamp_duty_futures_buy",
        "exchange_txn_futures",
        "sebi_fee",
        "gst_on_charges",
    ]
    return sorted({p["from"] for n in names for p in rules[n]})


def sigma_summary(sigmas: np.ndarray) -> dict[str, float]:
    """Percentiles of the windows' volatilities: the levels used in the NIFTY experiments."""
    q = np.percentile(sigmas, [5, 25, 50, 75, 95])
    return dict(zip(["p05", "p25", "median", "p75", "p95"], map(float, q), strict=True))
