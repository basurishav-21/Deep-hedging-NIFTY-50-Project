"""Spread estimators and the cost cases (ndh.spread), and the revised cost rate."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ndh.calibrate import cost_rate
from ndh.spread import (
    STRESS_HALF_SPREAD_POINTS,
    abdi_ranaldo,
    corwin_schultz,
    front_month,
    half_spread_points,
    monthly_spreads,
    tick_size,
)


def bouncing_prices(spread, daily_vol, n_days=400, n_trades=200, seed=0):
    """Daily high, low, close of trades at mid * (1 +- spread / 2) around a random-walk mid."""
    rng = np.random.default_rng(seed)
    step = daily_vol / np.sqrt(n_trades)
    log_mid = np.cumsum(rng.normal(0, step, n_days * n_trades)).reshape(n_days, n_trades)
    side = rng.choice([-1.0, 1.0], size=(n_days, n_trades))
    trades = np.exp(log_mid) * (1 + side * spread / 2)
    return trades.max(1), trades.min(1), trades[:, -1]


@pytest.mark.parametrize("estimator", [abdi_ranaldo, corwin_schultz])
def test_estimators_recover_a_spread_that_is_large_next_to_the_daily_range(estimator):
    high, low, close = bouncing_prices(spread=0.01, daily_vol=0.002)
    assert estimator(high, low, close) == pytest.approx(0.01, rel=0.35)


def test_corwin_schultz_reads_volatility_when_the_spread_is_tiny():
    # NIFTY-like: a 1-tick spread (about 4e-6) and a 1% daily range. The estimate is far above
    # the true spread: it is measuring the range, the reason the cost model does not use it.
    high, low, close = bouncing_prices(spread=4e-6, daily_vol=0.01)
    assert corwin_schultz(high, low, close) > 100 * 4e-6


def test_monthly_spreads_on_a_futures_table():
    days = pd.bdate_range("2024-01-01", periods=60)
    high, low, close = bouncing_prices(spread=0.002, daily_vol=0.001, n_days=60)
    futures = pd.DataFrame(
        {
            "date": days,
            "expiry": pd.Timestamp("2024-12-31"),
            "high": high,
            "low": low,
            "close": close,
        }
    )
    m = monthly_spreads(front_month(futures))
    assert list(m.month) == ["2024-01", "2024-02", "2024-03"]
    assert (m.corwin_schultz > 0).all() and m.days.sum() == 60


def test_front_month_skips_the_contract_on_its_expiry_day():
    d = pd.Timestamp("2024-01-25")
    futures = pd.DataFrame(
        {
            "date": [d, d],
            "expiry": [d, pd.Timestamp("2024-02-29")],
            "close": [1.0, 2.0],
            "high": 1.0,
            "low": 1.0,
        }
    )
    assert front_month(futures)["close"].tolist() == [2.0]


def test_tick_size_follows_the_nse_circular():
    assert tick_size(24000, dt.date(2024, 6, 1)) == 0.05  # before the April 2025 revision
    assert tick_size(24000, dt.date(2025, 6, 1)) == 0.10
    assert tick_size(14000, dt.date(2025, 6, 1)) == 0.05
    assert tick_size(31000, dt.date(2026, 6, 1)) == 0.20


def test_cost_cases_base_is_half_a_tick_and_stress_is_half_a_point():
    day = dt.date(2025, 6, 2)
    assert half_spread_points(day, 24000, "base") == 0.05
    assert half_spread_points(day, 24000, "stress") == STRESS_HALF_SPREAD_POINTS
    base, stress = cost_rate(day, 24000), cost_rate(day, 24000, spread_case="stress")
    assert base["half_spread"] == pytest.approx(0.05 / 24000)
    assert stress["c"] - base["c"] == pytest.approx((0.5 - 0.05) / 24000)
    with pytest.raises(ValueError):
        half_spread_points(day, 24000, "other")
