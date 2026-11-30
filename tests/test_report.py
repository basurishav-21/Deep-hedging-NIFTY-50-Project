"""Phase 11: the report script's rules and its writing into the docs (scripts/make_report.py)."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_report", ROOT / "scripts/make_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def fake_summary(costs, band_loss, ff_loss, sd=1e-6, seeds=5, option="european"):
    rows = []
    for i, c in enumerate(costs):
        for method, loss in [("band", band_loss[i]), ("feedforward", ff_loss[i])]:
            rows.append(
                {
                    "option": option,
                    "method": method,
                    "cost_index": i,
                    "cost": c,
                    "loss": loss,
                    "loss_sd": sd,
                    "price": np.log(loss),
                    "price_sd": sd,
                    "seeds": seeds,
                }
            )
    return pd.DataFrame(rows)


def test_band_vs_feedforward_rule():
    costs = [0.0, 1e-4, 1e-3]
    better = report.band_vs_feedforward(fake_summary(costs, [1.0, 1.0, 1.0], [1.1] * 3), "european")
    assert better["verdict"] == "holds" and better["clearly_better"] == 3
    worse = report.band_vs_feedforward(fake_summary(costs, [1.1] * 3, [1.0] * 3), "european")
    assert worse["verdict"] == "does not hold" and worse["clearly_worse"] == 3
    tied = report.band_vs_feedforward(
        fake_summary(costs, [1.0, 1.0, 1.0000001], [1.0, 1.0, 1.0], sd=1e-3), "european"
    )
    assert tied["verdict"] == "holds partly (never clearly worse)"


def test_plateau_finds_where_the_price_stops_changing():
    costs = [0.0, 1e-4, 1e-3, 2e-3, 4e-3]
    loss = np.exp([0.0221, 0.0222, 0.02256, 0.02256, 0.02256])
    p = report.plateau(fake_summary(costs, loss, loss), "european")
    assert p["found"] and p["cost"] == 1e-3 and abs(p["level"] - 0.02256) < 1e-9
    rising = np.exp([0.0221, 0.0222, 0.0223, 0.0224, 0.0225])
    assert report.plateau(fake_summary(costs, rising, rising), "european") == {"found": False}


def test_convergence_rule_compares_both_networks_to_one_target():
    fast = np.r_[np.linspace(1.03, 1.0222, 50), np.full(950, 1.0222)]
    slow = np.linspace(1.05, 1.0225, 1000)
    hist = [
        {"option": "european", "method": "band", "cost": 1e-3, "lr": 1e-3, "loss": fast.tolist()},
        {
            "option": "european",
            "method": "feedforward",
            "cost": 1e-3,
            "lr": 1e-3,
            "loss": slow.tolist(),
        },
    ]
    c = report.convergence(hist, "european", 1e-3, 1e-3)
    assert c["band"] is not None and c["band"] < 100
    assert c["feedforward"] is None  # never within 1e-4 of the band network's final loss


def test_backtest_verdict_follows_the_interval():
    assert report.comparison_verdict(-0.002, -0.0001) == "band network clearly less risky"
    assert report.comparison_verdict(0.0001, 0.002) == "band network clearly more risky"
    assert report.comparison_verdict(-0.001, 0.001) == "no clear difference"


def test_fill_replaces_only_the_marked_block(tmp_path):
    doc = tmp_path / "x.md"
    doc.write_text("intro\n<!-- REPORT:A:START -->\nold\n<!-- REPORT:A:END -->\noutro\n")
    assert report.fill(doc, "A", "new\nlines")
    assert (
        doc.read_text()
        == "intro\n<!-- REPORT:A:START -->\nnew\nlines\n<!-- REPORT:A:END -->\noutro\n"
    )
    assert not report.fill(doc, "B", "x")


def test_report_runs_with_nothing_and_with_a_replication(tmp_path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    shutil.copy(ROOT / "README.md", root / "README.md")
    for name in ["08-replication.md", "09-calibration.md", "10-backtest.md"]:
        shutil.copy(ROOT / "docs" / name, root / "docs" / name)
    results = tmp_path / "results"
    results.mkdir()

    import subprocess
    import sys

    cmd = [sys.executable, str(ROOT / "scripts/make_report.py"), "--results", str(results)]
    cmd += ["--root", str(root)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert out.count("pending") == 5
    assert "pending (Kaggle session 1)" in (root / "README.md").read_text(encoding="utf-8")

    # a replication: the paper's Table B1 costs, band network always a little better
    from ndh.paper_values import table_b1_loss

    rep = results / "replication_authors_grid"
    rep.mkdir()
    paper = table_b1_loss()
    rows = []
    for i, prow in paper.iterrows():
        for m in ["band", "feedforward", "whalley_wilmott"]:
            loss = prow[m] - (1e-5 if m == "band" else 0)
            rows.append(
                {
                    "option": "european",
                    "method": m,
                    "cost_index": i,
                    "cost": prow.cost,
                    "loss": loss,
                    "loss_sd": 2e-6,
                    "price": np.log(loss),
                    "price_sd": 2e-6,
                    "seeds": 5,
                }
            )
    pd.DataFrame(rows).to_csv(rep / "summary.csv", index=False)
    (rep / "config_used.json").write_text(json.dumps({"training": {"lr": 1e-3}}))
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    text = (root / "docs/08-replication.md").read_text(encoding="utf-8")
    assert "lower at 22/22 costs" in text and "| holds |" in text
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "at 22/22 costs (European; verdict: holds)" in readme
