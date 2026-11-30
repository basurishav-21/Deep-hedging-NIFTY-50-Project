"""Phase 10 tests: the real-path backtest (synthetic NIFTY-like data, no downloads needed)."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ndh.backtest import (
    METHODS,
    bootstrap_difference,
    entropic,
    futures_legs,
    groups,
    hedge_windows,
    make_windows,
    model_path,
    period_of,
    summarize,
    wealth_futures,
    wealth_spot,
)
from ndh.config import load_config
from ndh.data.rules import load_rules
from ndh.experiment import STRIKES, make_hedger
from ndh.market import make_time_grid
from ndh.options import OptionSpec
from ndh.pnl import terminal_wealth
from ndh.risk import entropic_risk
from ndh.units import to_rupees_per_lot

ROOT = Path(__file__).resolve().parents[1]
PERIODS = [
    {"from": "2010-01-04", "to": "2021-06-30", "c": 1.3e-4, "index": 1, "index_stress": 3},
    {"from": "2021-07-01", "to": "2026-11-27", "c": 1.5e-4, "index": 2, "index_stress": 4},
]


def synthetic_market(n_days=63 + 21 * 4 + 1, seed=0):
    """GBM-like daily closes from 2021 and two futures contracts alive on every day."""
    rng = np.random.default_rng(seed)
    days = [d.date() for d in pd.bdate_range("2021-01-04", periods=n_days)]
    closes = 15000 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
    daily = pd.DataFrame({"date": days, "nifty": closes, "vix": 18.0})
    expiries = days[10::20] + [date(2030, 1, 1), date(2030, 2, 1)]
    rows = []
    for d, s in zip(days, closes, strict=True):
        alive = [e for e in expiries if e >= d][:2]
        for k, e in enumerate(alive):
            rows.append({"date": d, "expiry": e, "close": s * (1.0005 + 0.0005 * k)})
    return daily, pd.DataFrame(rows), days


def cfg_for_test():
    cfg = load_config(ROOT / "configs/base.yaml")
    cfg["market"].update(maturity_days=21, days_per_year=252, time_grid="paper")
    cfg["periods"] = PERIODS
    cfg["seeds"] = [0, 1]
    return cfg


# ----------------------------------------------------------------------------- windows


def test_period_of_picks_the_period_the_day_falls_in():
    assert period_of(date(2013, 1, 1), PERIODS) == 0
    assert period_of(date(2021, 7, 1), PERIODS) == 1
    assert period_of(date(2026, 12, 31), PERIODS) == 1  # after the last start: last period
    with pytest.raises(ValueError):
        period_of(date(2009, 1, 1), PERIODS)


def test_windows_carry_dates_costs_and_periods():
    daily, _, _ = synthetic_market()
    w = make_windows(daily, load_rules(), PERIODS)
    assert len(w.table) == 4 and w.prices.shape == (4, 22)
    assert torch.allclose(w.prices[:, 0], torch.ones(4))
    assert all(len(d) == 22 for d in w.dates)
    assert w.dates[0][0] == w.table.start[0] and w.dates[0][-1] == w.table.end[0]
    assert (w.table.c > 5e-5).all() and (w.table.c < 5e-4).all()  # inside the paper grid
    assert list(w.table.period) == [0, 0, 1, 1] or set(w.table.period) <= {0, 1}


# ----------------------------------------------------------------------------- wealth


def test_spot_wealth_is_eq4_when_every_window_pays_the_same_cost():
    torch.manual_seed(0)
    prices = torch.exp(torch.cumsum(0.01 * torch.randn(5, 22), dim=1))
    prices = prices / prices[:, :1]
    hedge = torch.rand(5, 21)
    option = OptionSpec("european", 1.0)
    ours = wealth_spot(option, prices, hedge, torch.full((5,), 2e-4))
    expected = terminal_wealth(option.payoff(prices), prices, hedge, 2e-4)
    assert np.allclose(ours["P"], expected.numpy(), atol=1e-7)
    assert (ours["cost"] > 0).all() and (ours["turnover"] > 0).all()


def test_no_hedge_loses_exactly_the_payoff_and_pays_no_cost():
    daily, _, _ = synthetic_market()
    w = make_windows(daily, load_rules(), PERIODS)
    option = OptionSpec("european", 1.0)
    grid = make_time_grid(21, 252, "paper")
    hedge = hedge_windows("no_hedge", option, w, grid, cfg_for_test())
    out = wealth_spot(option, w.prices, hedge, w.cost)
    assert np.allclose(out["P"], -option.payoff(w.prices).numpy())
    assert (out["cost"] == 0).all()


def test_futures_legs_roll_on_expiry_day_and_pay_both_legs():
    days = [date(2024, 1, d) for d in [22, 23, 24, 25, 26]]  # 25 Jan is an expiry
    rows = []
    for d in days:
        rows.append({"date": d, "expiry": date(2024, 1, 25), "close": 100.0 + d.day})
        rows.append({"date": d, "expiry": date(2024, 2, 29), "close": 101.0 + d.day})
    futures = pd.DataFrame(rows)
    expired = (futures.date > date(2024, 1, 25)) & (futures.expiry == date(2024, 1, 25))
    futures = futures[~expired]
    legs = futures_legs(futures, days, level=100.0)
    # on 22-24 Jan hold the January contract; on 25 Jan (its expiry) roll into February
    assert list(legs.rolled) == [False, False, False, True]
    assert np.allclose(legs.now * 100, [122, 123, 124, 126])
    assert np.allclose(legs.next * 100, [123, 124, 125, 127])
    assert np.isclose(legs.old[3] * 100, 125.0)
    # constant holding of 1: gains are the price changes of the held contract,
    # costs = first buy + sell old and buy new on the roll day
    prices = torch.tensor([[1.0, 1.01, 1.02, 1.03, 1.04]])
    out = wealth_futures(
        OptionSpec("european", 1.0), prices, torch.ones(1, 4), torch.tensor([0.001]), [legs]
    )
    gains = (1 + 1 + 1 + 1) / 100
    paid = 0.001 * (1.22 + 1.25 + 1.26)
    payoff = 0.04
    assert np.isclose(out["P"][0], -payoff + gains - paid)
    assert np.isclose(out["turnover"][0], 1 + 2)


def test_futures_equal_to_spot_give_the_spot_result():
    days = [date(2024, 3, d) for d in range(4, 9)]
    spot = np.array([100.0, 101.0, 99.5, 102.0, 103.0])
    futures = pd.DataFrame({"date": days, "expiry": date(2024, 3, 28), "close": spot})
    legs = futures_legs(futures, days, level=100.0)
    prices = torch.tensor(spot[None, :] / 100.0)
    hedge = torch.tensor([[0.5, 0.6, 0.4, 0.7]])
    option = OptionSpec("european", 1.0)
    a = wealth_spot(option, prices, hedge, torch.tensor([3e-4]))
    b = wealth_futures(option, prices, hedge, torch.tensor([3e-4]), [legs])
    assert np.allclose(a["P"], b["P"], atol=1e-6) and np.allclose(a["cost"], b["cost"])


def test_missing_futures_close_leaves_the_window_out():
    days = [date(2024, 3, d) for d in range(4, 9)]
    futures = pd.DataFrame(
        {"date": days[:3] + days[4:], "expiry": date(2024, 3, 28), "close": 100.0}
    )
    assert futures_legs(futures, days, level=100.0) is None
    out = wealth_futures(
        OptionSpec("european", 1.0),
        torch.ones(1, 5),
        torch.zeros(1, 4),
        torch.tensor([1e-4]),
        [None],
    )
    assert np.isnan(out["P"]).all()


# ----------------------------------------------------------------------------- risk


def test_entropic_matches_the_risk_module():
    x = np.random.default_rng(1).normal(-0.02, 0.01, 300)
    assert np.isclose(entropic(x), entropic_risk(torch.tensor(x)).item())


def test_summary_and_rupees():
    p = np.array([-0.03, -0.01, 0.0, np.nan])
    s = summarize(p, np.array([0.001, 0.001, 0.0, np.nan]))
    assert s["windows"] == 3 and np.isclose(s["mean"], -0.04 / 3)
    assert np.isclose(s["es95"], 0.03)  # the worst window
    assert np.isclose(to_rupees_per_lot(0.0221, 24000, 75), 39780)


def test_bootstrap_of_identical_hedgers_is_zero_and_detects_a_clear_gap():
    rng = np.random.default_rng(0)
    a = [rng.normal(-0.02, 0.01, 200) for _ in range(3)]
    same = bootstrap_difference(a, a, n_boot=300)
    assert same["difference"] == 0 and same["low"] == 0 and same["high"] == 0
    worse = [x - 0.005 for x in a]  # the same months, always 0.005 worse
    gap = bootstrap_difference(a, worse, n_boot=300)
    assert np.isclose(gap["difference"], -0.005) and gap["high"] < 0


def test_groups_cover_all_windows():
    daily, _, _ = synthetic_market()
    w = make_windows(daily, load_rules(), PERIODS)
    g = groups(w.table, PERIODS)
    assert g["all windows"].all()
    thirds = g["sigma low third"] | g["sigma middle third"] | g["sigma high third"]
    assert thirds.all()
    assert (g["COVID (starts Feb-Jun 2020)"] | g["outside COVID"]).all()


# ----------------------------------------------------------------------------- the script


def test_backtest_script_end_to_end(tmp_path):
    daily, futures, _ = synthetic_market()
    data = tmp_path / "data"
    data.mkdir()
    daily.to_csv(data / "nifty_daily.csv", index=False)
    futures.to_csv(data / "nifty_futures.csv", index=False)
    cfg = {
        "base": str(ROOT / "configs/base.yaml"),
        "market": {
            "maturity_days": 21,
            "days_per_year": 252,
            "time_grid": "paper",
            "sigma": [0.1, 0.2],
        },
        "costs": {"values": [0.0, 1.3e-4, 1.5e-4, 2.1e-4, 2.3e-4]},
        "periods": PERIODS,
        "seeds": [0, 1],
    }
    (tmp_path / "bt.yaml").write_text(yaml.safe_dump(cfg))
    models = tmp_path / "models"
    models.mkdir()
    full = load_config(tmp_path / "bt.yaml")
    for kind in ["european", "lookback"]:
        option = OptionSpec(kind, STRIKES[kind])
        for method in ["band", "feedforward"]:
            for index in range(1, 5):
                for seed in [0, 1]:
                    torch.manual_seed(seed)
                    net = make_hedger(method, option, full, 0.0)
                    torch.save(net.state_dict(), model_path(models, method, kind, index, seed))
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/backtest_nifty.py"),
            "--config",
            str(tmp_path / "bt.yaml"),
            "--models",
            str(models),
            "--data",
            str(data),
            "--out",
            str(tmp_path / "out"),
            "--bootstrap",
            "200",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    out = tmp_path / "out"
    names = ["backtest.md", "summary.csv", "comparisons.csv", "breakdowns.csv", "per_window.csv"]
    names += ["fig_backtest_european.png", "fig_backtest_lookback.png"]
    for folder in [out, out / "stress_spread", out / "vix_sigma", out / "overlapping"]:
        for name in names:
            assert (folder / name).exists(), folder / name
    robust = (out / "robustness.md").read_text(encoding="utf-8")
    assert all(v in robust for v in ["main", "stress_spread", "vix_sigma", "overlapping"])
    # the stress variant charges more than the base variant on every window
    base = pd.read_csv(out / "per_window.csv")
    stress = pd.read_csv(out / "stress_spread/per_window.csv")
    assert (stress.c > base.c).all()
    assert len(pd.read_csv(out / "overlapping/per_window.csv")) > len(base)
    per = pd.read_csv(out / "per_window.csv")
    # 2 options x (2 networks x 2 seeds + 3 benchmarks) x 2 hedge prices x 4 windows
    assert len(per) == 2 * (2 * 2 + 3) * 2 * 4
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary.method) == set(METHODS)
    no_hedge = summary[(summary.method == "no_hedge") & (summary.hedge_price == "spot")]
    assert (no_hedge.mean_cost == 0).all()
    text = (out / "backtest.md").read_text(encoding="utf-8")
    assert "95% interval" in text and "Rs/lot" in text and "Breakdowns" in text


def test_block_bootstrap_widens_the_interval_for_correlated_windows():
    rng = np.random.default_rng(3)
    # strongly autocorrelated differences, as with overlapping windows
    base = np.repeat(rng.normal(0, 0.01, 60), 5)
    a, b = [base - 0.0005], [np.zeros_like(base)]
    iid = bootstrap_difference(a, b, n_boot=400, seed=1)
    blocks = bootstrap_difference(a, b, n_boot=400, seed=1, block=5)
    assert blocks["difference"] == iid["difference"]
    assert (blocks["high"] - blocks["low"]) > (iid["high"] - iid["low"])


def test_vix_sigma_source_uses_vix_where_it_exists():
    daily, _, _ = synthetic_market()
    w = make_windows(daily, load_rules(), PERIODS, sigma_source="vix")
    assert np.allclose(w.table.sigma, 0.18) and (w.table.sigma_from == "vix").all()
    daily["vix"] = np.nan
    w = make_windows(daily, load_rules(), PERIODS, sigma_source="vix")
    assert (w.table.sigma_from == "realised").all()
    assert np.allclose(w.table.sigma, w.table.realised_sigma)


def test_stress_case_selects_the_stress_networks():
    daily, _, _ = synthetic_market()
    base = make_windows(daily, load_rules(), PERIODS)
    stress = make_windows(daily, load_rules(), PERIODS, spread_case="stress")
    assert set(base.table.cost_index) <= {1, 2} and set(stress.table.cost_index) <= {3, 4}
    assert (stress.table.c > base.table.c).all()
