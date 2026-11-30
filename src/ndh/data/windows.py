"""Step 1.6: cut the NIFTY history into one-month hedging windows for the backtest (Phase 10).

Each window is ``length`` trading days (21 = about one month) of daily closes, i.e.
``length + 1`` prices, normalised so the first price is 1 (decision 4: normalised units).
It carries what the hedger is allowed to know at its start, and nothing from later:

* ``sigma``: realised volatility from the ``lookback`` daily log returns up to and including
  the start day, annualised with sqrt(252). Never uses prices inside the window.
* ``vix``: India VIX at the start, as an alternative volatility estimate (VIX / 100).
* ``cost_parts`` from configs/market_rules.yaml for the start date, and the lot size and
  NIFTY level needed to report results in rupees per lot (Phase 11).

Assumption (docs/01-data.md): a 63-trading-day (about 3-month) look-back for sigma.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ndh.data.rules import load_rules, rule_on

TRADING_DAYS_PER_YEAR = 252


def realised_vol(log_returns: np.ndarray) -> float:
    """Annualised sample standard deviation of daily log returns."""
    return float(np.std(log_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def build_windows(
    daily: pd.DataFrame,
    length: int = 21,
    step: int = 21,
    lookback: int = 63,
    rules: dict | None = None,
) -> list[dict]:
    """Windows from a daily table with columns ``date``, ``nifty`` and optionally ``vix``.

    ``step = length`` gives non-overlapping windows (the main backtest); ``step = 1`` gives
    overlapping ones (a secondary check with more, but correlated, samples).
    """
    rules = rules or load_rules()
    daily = daily.dropna(subset=["nifty"]).reset_index(drop=True)
    closes = daily["nifty"].to_numpy(dtype=float)
    log_ret = np.diff(np.log(closes))  # log_ret[i] = return from day i to day i + 1
    windows = []
    for start in range(lookback, len(daily) - length, step):
        day = daily.loc[start, "date"]
        past = log_ret[start - lookback : start]  # returns ending exactly at the start day
        prices = closes[start : start + length + 1]
        vix = daily.loc[start, "vix"] if "vix" in daily else np.nan
        windows.append(
            {
                "start": day,
                "end": daily.loc[start + length, "date"],
                "dates": list(daily.loc[start : start + length, "date"]),
                "prices": prices / prices[0],
                "level": float(prices[0]),
                "sigma": realised_vol(past),
                "vix": float(vix) / 100 if pd.notna(vix) else np.nan,
                "stt_sell_pct": rule_on(rules, "stt_futures_sell", day),
                "exchange_pct": rule_on(rules, "exchange_txn_futures", day),
                "lot_size": rule_on(rules, "nifty_lot_size", day),
            }
        )
    return windows
