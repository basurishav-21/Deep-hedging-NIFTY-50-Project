"""Phase 8 tests: the paper's table values, one experiment, and the sweep -> figures pipeline."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ndh.config import cost_grid, load_config
from ndh.experiment import run_one
from ndh.paper_values import METHODS, table_b1_loss, table_b2_price, table_b4_price

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- the paper's tables


@pytest.mark.parametrize("table", [table_b1_loss, table_b2_price, table_b4_price])
def test_tables_have_the_22_paper_costs(table):
    df = table()
    assert len(df) == 22
    np.testing.assert_allclose(
        df.cost, cost_grid(load_config(ROOT / "configs/base.yaml")), atol=6e-7
    )


def test_tables_b1_and_b2_agree_with_each_other():
    """Price = log(loss) for lambda = 1: the paper's own Tables B1 and B2 must agree on every
    row, to the 6 decimals printed. This checks our typing as much as the paper."""
    b1, b2 = table_b1_loss(), table_b2_price()
    for m in METHODS:
        gap = np.abs(np.log(b1[m]) - b2[m])
        assert gap.max() < 2.5e-6, m


def test_table_b4_is_the_lookback_not_a_copy():
    assert table_b4_price().band.iloc[0] == pytest.approx(0.018040)
    assert not np.allclose(table_b4_price().band, table_b2_price().band)


# ---------------------------------------------------------------- one experiment


def tiny_config(tmp_path: Path, time_grid: str = "authors") -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(
        f"base: {(ROOT / 'configs/base.yaml').as_posix()}\n"
        f"market:\n  time_grid: {time_grid}\n"
        "training:\n  n_paths: 500\n  n_iterations: 3\n  n_eval: 2\n"
        "seeds: [0]\ndevice: cpu\n"
    )
    return path


@pytest.mark.parametrize("method", ["band", "feedforward", "whalley_wilmott"])
def test_run_one_returns_a_complete_row(tmp_path, method):
    cfg = load_config(tiny_config(tmp_path))
    res = run_one(cfg, "european", method, 1e-3, seed=0)
    for key in ["option", "method", "cost", "seed", "loss", "price", "utility", "time_grid"]:
        assert key in res.row
    assert res.row["utility"] == -res.row["loss"]
    assert len(res.history) == (0 if method == "whalley_wilmott" else 3)


def test_run_one_is_reproducible(tmp_path):
    cfg = load_config(tiny_config(tmp_path))
    a = run_one(cfg, "lookback", "band", 5e-4, seed=1)
    b = run_one(cfg, "lookback", "band", 5e-4, seed=1)
    assert a.row["loss"] == b.row["loss"] and a.history == b.history


# ---------------------------------------------------------------- sweep -> figures


def test_sweep_resumes_and_figures_are_made(tmp_path):
    cfg, out = tiny_config(tmp_path), tmp_path / "sweep"
    sweep = [
        sys.executable,
        str(ROOT / "scripts/run_sweep.py"),
        "--config",
        str(cfg),
        "--out",
        str(out),
        "--cost-indices",
        "0,11,21",
    ]
    first = subprocess.run(sweep, capture_output=True, text=True, cwd=ROOT, check=True)
    assert "18 jobs in this shard, 0 already done" in first.stdout
    again = subprocess.run(sweep, capture_output=True, text=True, cwd=ROOT, check=True)
    assert "18 already done" in again.stdout
    results = pd.read_csv(out / "results.csv")
    assert len(results) == 18 and set(results.method) == set(METHODS)
    assert len(list((out / "models").glob("*.pt"))) == 12  # trained networks only

    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make_figures.py"), "--results", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    for name in [
        "fig2_european.png",
        "fig3_bands.png",
        "fig4_european.png",
        "fig5_lookback.png",
        "fig6_lookback.png",
        "comparison.md",
        "summary.csv",
    ]:
        assert (out / name).exists(), name
    text = (out / "comparison.md").read_text(encoding="utf-8")
    assert "Table B1" in text and "Table B4" in text and "claims, checked" in text
    assert math.isfinite(pd.read_csv(out / "summary.csv").price.mean())


# ---------------------------------------------------------------- Phase 9: NIFTY calibration


def test_cost_rate_parts_add_up_and_follow_the_tax_periods():
    import datetime as dt

    from ndh.calibrate import cost_rate

    before = cost_rate(dt.date(2026, 3, 2), 25000.0)
    after = cost_rate(dt.date(2026, 4, 1), 25000.0)
    for c in (before, after):
        assert c["c"] == pytest.approx(sum(v for k, v in c.items() if k != "c"))
    assert after["stt"] == pytest.approx(0.05 / 100 / 2)  # 0.05% on sells, averaged over sides
    assert after["c"] - before["c"] == pytest.approx((0.05 - 0.02) / 100 / 2)
    assert 1e-4 < before["c"] < 3.5e-4  # inside the paper's cost grid


def test_half_spread_shrinks_as_the_index_rises():
    import datetime as dt

    from ndh.calibrate import cost_rate

    day = dt.date(2018, 6, 1)
    assert cost_rate(day, 5000.0)["half_spread"] == pytest.approx(
        2 * cost_rate(day, 10000.0)["half_spread"]
    )


def test_sigma_range_gives_each_path_its_own_volatility(tmp_path):
    import torch

    from ndh.market import make_time_grid
    from ndh.options import OptionSpec
    from ndh.train import MarketSetup, simulate_wealth

    path = tmp_path / "range.yaml"
    path.write_text(
        f"base: {(ROOT / 'configs/base.yaml').as_posix()}\n"
        "market:\n  maturity_days: 21\n  days_per_year: 252\n  sigma: [0.08, 0.24]\n"
        "costs:\n  values: [0.0, 0.00015]\n"
        "training:\n  n_paths: 400\n  n_iterations: 2\n  n_eval: 2\nseeds: [0]\n"
    )
    cfg = load_config(path)
    assert cost_grid(cfg) == [0.0, 0.00015]
    res = run_one(cfg, "european", "band", 0.00015, seed=0)
    assert res.row["sigma"] == "[0.08, 0.24]" and math.isfinite(res.row["loss"])

    # per-path sigma: the spread of terminal log prices grows with that path's sigma
    from ndh.market import simulate_gbm

    grid = make_time_grid(21, 252)
    sig = torch.cat([torch.full((20000,), 0.08), torch.full((20000,), 0.24)])
    s = simulate_gbm(
        40000, sig, grid, generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    low, high = s[:20000, -1].log().std(), s[20000:, -1].log().std()
    assert (high / low).item() == pytest.approx(3.0, rel=0.05)
    setup = MarketSetup(OptionSpec("lookback", 1.03), grid, (0.08, 0.24), 1e-4)
    from ndh.hedgers import NoTransactionBandHedger

    w = simulate_wealth(
        NoTransactionBandHedger(setup.option), setup, 300, torch.Generator().manual_seed(1)
    )
    assert w.shape == (300,) and torch.isfinite(w).all()


# ---------------------------------------------------------------- parallel shards (Kaggle)


def test_two_shards_merge_into_the_same_results_as_one_run(tmp_path):
    cfg = tiny_config(tmp_path)

    def sweep(out, *extra):
        cmd = [sys.executable, str(ROOT / "scripts/run_sweep.py"), "--config", str(cfg)]
        cmd += ["--out", str(out), "--options", "european", "--cost-indices", "0,21", *extra]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=True)

    sweep(tmp_path / "one")
    sweep(tmp_path / "par" / "shard1", "--shard", "1/2")
    sweep(tmp_path / "par" / "shard2", "--shard", "2/2")
    merge = [sys.executable, str(ROOT / "scripts/merge_shards.py"), "--into"]
    merge += [str(tmp_path / "par"), str(tmp_path / "par/shard1"), str(tmp_path / "par/shard2")]
    subprocess.run(merge, capture_output=True, text=True, cwd=ROOT, check=True)
    subprocess.run(merge, capture_output=True, text=True, cwd=ROOT, check=True)  # rerun: no dupes

    key = ["option", "method", "cost_index", "seed", "lr"]
    one = pd.read_csv(tmp_path / "one/results.csv").sort_values(key).reset_index(drop=True)
    par = pd.read_csv(tmp_path / "par/results.csv").sort_values(key).reset_index(drop=True)
    assert len(par) == len(one) == 6
    # each job is fully determined by its seed, whichever shard ran it
    assert np.allclose(par.loss, one.loss, rtol=0, atol=1e-12)
    assert len(list((tmp_path / "par/models").glob("*.pt"))) == 4
    lines = (tmp_path / "par/histories.jsonl").read_text().splitlines()
    assert len(lines) == 4


def test_deadline_stops_before_starting_jobs_that_cannot_finish(tmp_path):
    cfg, out = tiny_config(tmp_path), tmp_path / "sweep"
    cmd = [sys.executable, str(ROOT / "scripts/run_sweep.py"), "--config", str(cfg)]
    cmd += ["--out", str(out), "--options", "european", "--deadline", "1"]  # already passed
    run = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, check=True)
    assert "deadline: stopping" in run.stdout and not (out / "results.csv").exists()
