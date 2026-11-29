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
