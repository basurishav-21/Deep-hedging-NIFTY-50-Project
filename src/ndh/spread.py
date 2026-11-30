"""Phase 9 (revised): estimate the bid-ask spread of NIFTY futures from daily prices.

NSE does not publish historical bid and ask quotes for free, but each day's F&O file has the
front-month future's high, low and close. Two published estimators recover the spread from
exactly these numbers:

* Abdi and Ranaldo (2017), "A simple estimation of bid-ask spreads from daily close, high, and
  low prices", Review of Financial Studies 30(12). With c_t = log close and
  eta_t = (log high + log low) / 2 (the day's mid-range):

      S^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})]

  We estimate it per calendar month: S = sqrt(max(4 * mean of the products, 0)).

* Corwin and Schultz (2012), "A simple way to estimate bid-ask spreads from daily high and low
  prices", Journal of Finance 67(2). From two consecutive days' highs and lows:

      beta  = ln(H_t / L_t)^2 + ln(H_{t+1} / L_{t+1})^2
      gamma = ln(max(H_t, H_{t+1}) / min(L_t, L_{t+1}))^2
      alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2))
      S     = 2 (e^alpha - 1) / (1 + e^alpha)

  with the paper's adjustment for overnight moves (day t+1's range is shifted when it lies
  entirely above or below day t's close) and negative two-day estimates set to zero before
  averaging over the month, as the paper recommends.

Both give S as a fraction of the price. On NIFTY futures they fail: Corwin-Schultz gives a
median spread of about 26 index points (more than 100 ticks) and Abdi-Ranaldo gives exactly zero
in more than half of all months. Both are tracking the day's price range, not the quotes. The
true spread is a few ticks, far smaller than a day's range, which is where both methods break
down. So they are reported as evidence (results/calibration/spread_evidence.md) and the cost
model uses ``half_spread_points`` instead.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

_K = 3.0 - 2.0 * math.sqrt(2.0)


def front_month(futures: pd.DataFrame) -> pd.DataFrame:
    """One row per day: the contract with the nearest expiry strictly after that day.

    Same rule as the futures hedge of the backtest, so expiry-day trading is left out.
    """
    alive = futures[futures["expiry"] > futures["date"]]
    return alive.sort_values(["date", "expiry"]).groupby("date", as_index=False).first()


def abdi_ranaldo(high, low, close) -> float:
    """Spread S (fraction of price) from one block of consecutive days; nan if too few days."""
    c = np.log(np.asarray(close, dtype=float))
    eta = (np.log(np.asarray(high, dtype=float)) + np.log(np.asarray(low, dtype=float))) / 2
    if len(c) < 3:
        return float("nan")
    products = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    return float(math.sqrt(max(4.0 * products.mean(), 0.0)))


def corwin_schultz(high, low, close) -> float:
    """Spread S (fraction of price) from one block of consecutive days; nan if too few days."""
    h = np.asarray(high, dtype=float).copy()
    lo = np.asarray(low, dtype=float).copy()
    c = np.asarray(close, dtype=float)
    if len(h) < 3:
        return float("nan")
    h2, l2 = h[1:].copy(), lo[1:].copy()
    # overnight adjustment (Corwin and Schultz 2012, Section II.B)
    up = l2 > c[:-1]
    down = h2 < c[:-1]
    shift = np.where(up, l2 - c[:-1], np.where(down, h2 - c[:-1], 0.0))
    h2, l2 = h2 - shift, l2 - shift
    beta = np.log(h[:-1] / lo[:-1]) ** 2 + np.log(h2 / l2) ** 2
    gamma = np.log(np.maximum(h[:-1], h2) / np.minimum(lo[:-1], l2)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return float(np.maximum(spread, 0.0).mean())


def monthly_spreads(front: pd.DataFrame) -> pd.DataFrame:
    """Both estimators per calendar month, as fractions of price and in index points."""
    front = front.sort_values("date")
    month = pd.to_datetime(front["date"]).dt.to_period("M")
    rows = []
    for m, g in front.groupby(month):
        level = float(g["close"].mean())
        ar = abdi_ranaldo(g["high"], g["low"], g["close"])
        cs = corwin_schultz(g["high"], g["low"], g["close"])
        rows.append(
            {
                "month": str(m),
                "days": len(g),
                "level": level,
                "abdi_ranaldo": ar,
                "corwin_schultz": cs,
                "abdi_ranaldo_points": ar * level,
                "corwin_schultz_points": cs * level,
            }
        )
    return pd.DataFrame(rows)


def tick_size(level: float, day=None) -> float:
    """NIFTY futures tick in index points.

    0.05 until NSE circular NSE/FAOP/67135 (first applied in April 2025); from then 0.05 up to
    15,000, 0.10 up to 30,000, 0.20 above.
    """
    if day is not None and pd.Timestamp(day) < pd.Timestamp("2025-04-15"):
        return 0.05
    return 0.05 if level <= 15000 else (0.10 if level <= 30000 else 0.20)


SPREAD_CASES = ("base", "stress")
STRESS_HALF_SPREAD_POINTS = 0.5


def half_spread_points(day, level: float, case: str = "base") -> float:
    """Half spread paid per trade, in index points, for the two cost cases.

    base:   half a tick. A quote can never be tighter than one tick, so this is the smallest
            possible cost; the near-month NIFTY future, one of the most traded index futures
            in the world, is assumed to be quoted at or near that minimum.
    stress: 0.5 index points (5-10 ticks), the earlier cautious assumption, kept to show how much
            the results depend on the spread.

    The daily-price estimators above cannot separate a spread this small from the day's price
    range (see results/calibration/spread_evidence.md), so they are reported, not used.
    """
    if case == "base":
        return tick_size(level, day) / 2
    if case == "stress":
        return STRESS_HALF_SPREAD_POINTS
    raise ValueError(f"unknown spread case: {case!r}")
