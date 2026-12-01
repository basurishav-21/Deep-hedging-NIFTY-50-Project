"""Export everything the research dashboard shows, from the result files, into dashboard/site/data.

    python scripts/export_dashboard.py              # all data + model weights
    python scripts/export_dashboard.py --no-weights # data only (no PyTorch needed)
    python scripts/export_dashboard.py --fixtures   # also the PyTorch reference used by the
                                                    # dashboard's parity tests

The page never reads results/ itself and never trains anything: this script is the one place
that turns result files into what the page draws. Every verdict is computed by the same
functions as scripts/make_report.py, so the dashboard and the README cannot disagree.
Anything not produced yet (Kaggle session 2, the backtest) is exported as
{"status": "pending"} and the page shows it as pending.

Output files are plain JavaScript (``window.NDH[name] = {...}``) rather than JSON, so the built
page also works when opened straight from disk (file://), where browsers block fetch().
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ndh.paper_values import table_b1_loss, table_b2_price, table_b4_price  # noqa: E402

SCHEMA_VERSION = 1
REP = ROOT / "results" / "replication_authors_grid"
OPTIONS = ["european", "lookback"]
METHODS = ["band", "feedforward", "whalley_wilmott"]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MR = _module("make_report", ROOT / "scripts" / "make_report.py")  # the fixed rules


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _num(x):
    """JSON-safe number: NaN -> None, numpy -> python."""
    if x is None:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    x = float(x)
    return None if math.isnan(x) else x


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    out = []
    for _, r in df[cols].iterrows():
        out.append({c: (_num(r[c]) if not isinstance(r[c], str) else r[c]) for c in cols})
    return out


def _parse_md_table(text: str, header_start: str) -> list[list[str]]:
    """Rows (as cell lists) of the first markdown table whose header starts with header_start."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|") and line.strip("| ").startswith(header_start):
            rows = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            return rows
    raise ValueError(f"table starting {header_start!r} not found")


def _md_number(cell: str) -> float:
    """'5.5×10⁻⁴' -> 5.5e-4, '−2,428' -> -2428, '0.022675 ± 0.000032' -> 0.022675."""
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    s = cell.replace("−", "-").replace(",", "").split("±")[0].strip()
    m = re.match(r"^([+-]?[\d.]+)×10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)$", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2).translate(sup))
    return float(s)


# ----------------------------------------------------------------------------- replication


def replication() -> dict:
    if not (REP / "summary.csv").exists():
        return {"status": "pending", "waiting_for": "Kaggle session 1"}
    mf = _module("make_figures", ROOT / "scripts" / "make_figures.py")
    summary = pd.read_csv(REP / "summary.csv")
    per_seed = pd.read_csv(REP / "results.csv")
    cfg = json.loads((REP / "config_used.json").read_text())
    histories = [json.loads(x) for x in (REP / "histories.jsonl").read_text().splitlines()]
    lr = cfg["training"]["lr"]
    costs = sorted(summary.cost.unique())

    ledger = []
    for option in OPTIONS:
        c1 = MR.band_vs_feedforward(summary, option)
        ledger.append(
            {
                "id": f"lowest-loss-{option}",
                "claim": f"{option.capitalize()}: the band network has the lowest loss",
                "rule": "band ≤ feed-forward at ≥ 90% of costs, never worse by > 2 standard errors",
                "result": f"lower at {c1['better']}/{c1['n']} costs, clearly lower at "
                f"{c1['clearly_better']}, clearly higher at {c1['clearly_worse']}",
                "verdict": c1["verdict"],
                "detail": c1,
                "source": "results/replication_authors_grid/summary.csv",
            }
        )

    cells = []
    for table, what, name in [
        (table_b1_loss(), "loss", "B1"),
        (table_b2_price(), "price", "B2"),
        (table_b4_price(), "price", "B4"),
    ]:
        option = "lookback" if name == "B4" else "european"
        for _, prow in table.iterrows():
            match = np.isclose(summary.cost, prow.cost, rtol=0, atol=6e-7)
            for method in METHODS:
                ours = summary[match & (summary.option == option) & (summary.method == method)]
                if not len(ours):
                    continue
                o = ours.iloc[0]
                err = math.sqrt(
                    float(MR.se(o[f"{what}_sd"], o.seeds)) ** 2
                    + float(MR.se(prow[f"{method}_sd"], 5)) ** 2
                )
                diff = float(o[what] - prow[method])
                cells.append(
                    {
                        "table": name,
                        "method": method,
                        "cost": float(prow.cost),
                        "ours": float(o[what]),
                        "ours_sd": float(o[f"{what}_sd"]),
                        "seeds": int(o.seeds),
                        "paper": float(prow[method]),
                        "paper_sd": float(prow[f"{method}_sd"]),
                        "diff": diff,
                        "err2": MR.Z * err,
                        "within": abs(diff) <= MR.Z * err,
                    }
                )
    for table, name, title in [
        (table_b1_loss(), "B1", "Table B1 (European loss)"),
        (table_b2_price(), "B2", "Table B2 (European price)"),
    ]:
        what = "loss" if name == "B1" else "price"
        c2 = MR.against_paper(summary, table, "european", what)
        mine = [c for c in cells if c["table"] == name]
        assert c2["within"] == sum(c["within"] for c in mine), "cell rule drifted from make_report"
        ledger.append(
            {
                "id": f"match-{name}",
                "claim": f"Our numbers match {title}",
                "rule": "≥ 80% of cells within 2 standard errors (≥ 50%: mostly)",
                "result": f"{c2['within']}/{c2['n']} cells: "
                + "; ".join(f"{MR.LABEL[m]} {w}/{n}" for m, (w, n, _g) in c2["by_method"].items()),
                "verdict": c2["verdict"],
                "detail": {"within": c2["within"], "n": c2["n"]},
                "source": "results/replication_authors_grid/summary.csv + src/ndh/paper_values.py",
            }
        )

    plateaus = {}
    for option in OPTIONS:
        p = MR.plateau(summary, option)
        plateaus[option] = p
        verdict = (
            "does not hold"
            if not p.get("found")
            else "holds"
            if p["cost"] <= 4 * MR.PAPER_PLATEAU_COST
            else "holds, at a higher cost than the paper"
        )
        ledger.append(
            {
                "id": f"no-hedge-{option}",
                "claim": f"{option.capitalize()}: it learns not to hedge at high cost",
                "rule": "band price flat (within 2×10⁻⁵) from some cost on",
                "result": f"flat from c = {p['cost']:.2e}" if p.get("found") else "no flat region",
                "verdict": verdict,
                "detail": {k: _num(v) for k, v in p.items() if k != "found"},
                "source": "results/replication_authors_grid/summary.csv",
            }
        )

    convergence = []
    for option in OPTIONS:
        for ci in [11, 21]:
            conv = MR.convergence(histories, option, costs[ci], lr)
            n = conv["iterations"]
            band, ff = conv["band"], conv["feedforward"]
            faster = band is not None and (ff is None or band < ff)
            convergence.append(
                {"option": option, "cost_index": ci, "cost": float(costs[ci]), **conv}
            )
            ledger.append(
                {
                    "id": f"faster-{option}-{ci}",
                    "claim": f"{option.capitalize()}, c = {costs[ci]:.1e}: "
                    "band network trains faster",
                    "rule": "fewer iterations for the 20-iteration average loss to come within "
                    "10⁻⁴ of the better network's final loss",
                    "result": f"band {band if band is not None else f'not within {n}'}, "
                    f"feed-forward {ff if ff is not None else f'not within {n}'}",
                    "verdict": "holds" if faster else "does not hold",
                    "detail": {"band": band, "feedforward": ff, "iterations": n},
                    "source": "results/replication_authors_grid/histories.jsonl",
                }
            )

    slopes = []
    for option in OPTIONS:
        p0 = mf.p_zero(summary, option)
        for method in METHODS:
            k = mf.scaling_slope(summary, option, method, p0)
            slopes.append({"option": option, "method": method, "exponent": _num(k), "p0": p0})
            if option == "european" and not math.isnan(k):
                ledger.append(
                    {
                        "id": f"scaling-{method}",
                        "claim": f"European, {MR.LABEL[method]}: price spread grows like c^(2/3)",
                        "rule": "fitted exponent for c ≤ e⁻⁷ within 2/3 ± 0.15",
                        "result": f"{k:.2f}",
                        "verdict": "holds" if abs(k - 2 / 3) <= 0.15 else "does not hold",
                        "detail": {"exponent": k},
                        "source": "results/replication_authors_grid/summary.csv",
                    }
                )

    return {
        "status": "ready",
        "settings": {
            "time_grid": cfg["market"]["time_grid"],
            "sigma": cfg["market"]["sigma"],
            "maturity_days": cfg["market"]["maturity_days"],
            "days_per_year": cfg["market"]["days_per_year"],
            "n_paths": cfg["training"]["n_paths"],
            "n_iterations": cfg["training"]["n_iterations"],
            "n_eval": cfg["training"]["n_eval"],
            "lr": lr,
            "seeds": cfg["seeds"],
            "lam": cfg["risk"]["lam"],
        },
        "costs": [float(c) for c in costs],
        "summary": _records(
            summary,
            [
                "option",
                "method",
                "cost_index",
                "cost",
                "loss",
                "loss_sd",
                "price",
                "price_sd",
                "seeds",
            ],
        ),
        "per_seed": _records(
            per_seed[np.isclose(per_seed.lr, lr)],
            ["option", "method", "cost_index", "seed", "loss", "price"],
        ),
        "paper": {
            "B1": _records(table_b1_loss(), list(table_b1_loss().columns)),
            "B2": _records(table_b2_price(), list(table_b2_price().columns)),
            "B4": _records(table_b4_price(), list(table_b4_price().columns)),
        },
        "cells": cells,
        "ledger": ledger,
        "plateaus": {k: {kk: _num(vv) for kk, vv in v.items()} for k, v in plateaus.items()},
        "convergence": convergence,
        "slopes": slopes,
        "rules": {
            "Z": MR.Z,
            "reproduced": MR.REPRODUCED,
            "mostly": MR.MOSTLY,
            "converged": MR.CONVERGED,
            "paper_plateau_cost": MR.PAPER_PLATEAU_COST,
            "paper_no_hedge": MR.PAPER_NO_HEDGE,
        },
    }


def histories() -> dict:
    """Training curves: the seed-mean per (option, method, cost, lr), plus every seed at the two
    costs of Figures 4 and 6. Stored as integers of (loss - 1) x 1e7 to keep the file small."""
    if not (REP / "histories.jsonl").exists():
        return {"status": "pending"}
    rows = [json.loads(x) for x in (REP / "histories.jsonl").read_text().splitlines()]
    costs = sorted({r["cost"] for r in rows})
    enc = lambda a: [int(round((v - 1.0) * 1e7)) for v in a]  # noqa: E731
    groups: dict = {}
    for r in rows:
        ci = min(range(len(costs)), key=lambda i: abs(costs[i] - r["cost"]))
        key = f"{r['option']}|{r['method']}|{ci}|{r['lr']}"
        groups.setdefault(key, []).append(r)
    mean, seeds = {}, {}
    for key, rs in groups.items():
        arr = np.mean(np.vstack([r["loss"] for r in rs]), axis=0)
        mean[key] = enc(arr)
        _, _, ci, _ = key.split("|")
        if int(ci) in (11, 21):
            seeds[key] = {str(r["seed"]): enc(r["loss"]) for r in rs}
    return {"status": "ready", "scale": 1e7, "offset": 1.0, "mean": mean, "seeds": seeds}


# ------------------------------------------------------------------- findings (docs/08 §6)


def findings() -> dict:
    """The evidence tables of docs/08 section 6. These come from ad hoc checks on 30 Nov that
    were written up in the doc rather than saved as result files, so they are parsed from it;
    tests/test_export_dashboard.py pins every value."""
    text = (ROOT / "docs" / "08-replication.md").read_text(encoding="utf-8")
    drift = [
        {
            "simulation": r[0],
            "price": _md_number(r[1]),
            "sd": _md_number(r[1].split("±")[1]) if "±" in r[1] else None,
        }
        for r in _parse_md_table(text, "Simulation | Price of not hedging")
    ]
    ww = [
        {
            "cost": _md_number(r[0]),
            "paper_sd": _md_number(r[1]),
            "drift_eq20": _md_number(r[2]),
            "driftfree_eq20": _md_number(r[3]),
            "driftfree_0874": _md_number(r[4]),
        }
        for r in _parse_md_table(text, "Cost c | Paper sd")
    ]
    m = re.search(
        r"factor 0\.75\s+gives \+(\d+) and \+(\d+), factor 1\.26 gives −(\d+) and −(\d+)", text
    )
    other_factors = [
        {"factor": 0.75, "cost": 1.9e-3, "gap": float(m.group(1))},
        {"factor": 0.75, "cost": 6.7e-3, "gap": float(m.group(2))},
        {"factor": 1.26, "cost": 1.9e-3, "gap": -float(m.group(3))},
        {"factor": 1.26, "cost": 6.7e-3, "gap": -float(m.group(4))},
    ]
    lookback = [
        {
            "cost": _md_number(r[0]),
            "paper": _md_number(r[1]),
            "ours": _md_number(r[2]),
            "gap": _md_number(r[3]),
        }
        for r in _parse_md_table(text, "Cost c | Paper (Table B4)")
    ]
    try:  # written by make_report.py once Kaggle session 3 (drift-free) exists
        runs = [
            {
                "simulation": r[0],
                "within": int(r[1].split("/")[0]),
                "n": int(r[1].split("/")[1]),
                "level": _md_number(r[2]),
            }
            for r in _parse_md_table(text, "Simulation | Table B2 cells within")
        ]
        driftfree_run = {"status": "ready", "runs": runs}
    except ValueError:
        driftfree_run = {"status": "pending", "waiting_for": "Kaggle session 3"}
    return {
        "source": "docs/08-replication.md section 6 (checks run 30 Nov 2026)",
        "drift": drift,
        "driftfree_run": driftfree_run,
        "ww_width": ww,
        "ww_other_factors": other_factors,
        "lookback_continuous": lookback,
    }


# ----------------------------------------------------------------------------- NIFTY


def nifty() -> dict:
    from ndh.spread import tick_size

    cal = ROOT / "results" / "calibration"
    out: dict = {}
    w = pd.read_csv(cal / "windows_calibrated.csv")
    out["windows"] = _records(
        w,
        [
            "start",
            "end",
            "level",
            "sigma",
            "vix",
            "stt_sell_pct",
            "exchange_pct",
            "lot_size",
            "c",
            "c_stress",
        ],
    )
    caltext = (cal / "calibration.md").read_text(encoding="utf-8")
    sig = _parse_md_table(caltext, "5th pct")[0]
    out["sigma_percentiles"] = dict(
        zip(["p05", "p25", "median", "p75", "p95"], [float(x) for x in sig], strict=True)
    )
    periods = []
    for r in _parse_md_table(caltext, "From | To | Days"):
        f = [x.replace("*", "").replace(",", "") for x in r]
        periods.append(
            {
                "from": f[0],
                "to": f[1],
                "days": int(f[2]),
                "median_level": float(f[3]),
                "tick": float(f[4]),
                "stt_half": float(f[5]),
                "stamp_half": float(f[6]),
                "fees_gst": float(f[7]),
                "half_spread_base": float(f[8]),
                "c_base": float(f[9]),
                "half_spread_stress": float(f[10]),
                "c_stress": float(f[11]),
            }
        )
    out["periods"] = periods
    vix = re.search(r"median ([\d.]+); correlation with realised sigma (\d+\.\d+)", caltext)
    out["vix_median"], out["vix_corr"] = float(vix.group(1)), float(vix.group(2))

    ms = pd.read_csv(cal / "monthly_spreads.csv")
    ms["tick"] = [
        tick_size(lv, pd.Timestamp(m + "-15")) for m, lv in zip(ms.month, ms.level, strict=True)
    ]
    out["monthly_spreads"] = _records(
        ms, ["month", "days", "level", "abdi_ranaldo_points", "corwin_schultz_points", "tick"]
    )

    rules = yaml.safe_load((ROOT / "configs" / "market_rules.yaml").read_text())
    out["rules"] = {
        k: [
            {
                "from": str(p["from"]),
                "value": p["value"],
                "source": p.get("source", ""),
                "status": p.get("status", ""),
            }
            for p in rules[k]
        ]
        for k in ["stt_futures_sell", "exchange_txn_futures", "nifty_lot_size", "expiry_weekday"]
    }

    dr = (ROOT / "results" / "data" / "data_report.md").read_text(encoding="utf-8")
    td = re.search(r"Trading days: \*\*([\d,]+)\*\*, (\S+) to (\S+)\.", dr)
    out["data"] = {
        "trading_days": int(td.group(1).replace(",", "")),
        "first_day": td.group(2),
        "last_day": td.group(3),
        "agreement": [
            dict(zip(["comparison", "days", "within", "median_gap", "largest_gap"], r, strict=True))
            for r in _parse_md_table(dr, "Comparison | Days")
        ],
        "big_moves": [
            {
                "date": r[0],
                "log_return": float(r[1].replace("+", "")),
                "close": float(r[2].replace(",", "")),
            }
            for r in _parse_md_table(dr, "Date | Log return")
        ],
        "lot_mismatches": int(re.search(r"Mismatches: (\d+)", dr).group(1)),
        "lot_days_checked": int(re.search(r"Days checked \(UDiFF era\): (\d+)", dr).group(1)),
    }

    sim = ROOT / "results" / "nifty_sim" / "summary.csv"
    if sim.exists():
        s = pd.read_csv(sim)
        out["simulation"] = {
            "status": "ready",
            "summary": _records(
                s,
                [
                    "option",
                    "method",
                    "cost_index",
                    "cost",
                    "loss",
                    "loss_sd",
                    "price",
                    "price_sd",
                    "seeds",
                ],
            ),
            "verdicts": {o: MR.band_vs_feedforward(s, o) for o in OPTIONS},
        }
    else:
        out["simulation"] = {"status": "pending", "waiting_for": "Kaggle session 2"}

    bt = ROOT / "results" / "backtest"
    if (bt / "comparisons.csv").exists():
        variants = {}
        for name, folder in [("main", bt)] + [
            (p.name, p)
            for p in sorted(bt.iterdir())
            if p.is_dir() and (p / "comparisons.csv").exists()
        ]:
            comp = pd.read_csv(folder / "comparisons.csv")
            comp["verdict"] = [
                MR.comparison_verdict(lo, hi) for lo, hi in zip(comp.low, comp.high, strict=True)
            ]
            variants[name] = {
                "comparisons": json.loads(comp.to_json(orient="records")),
                "summary": json.loads(
                    pd.read_csv(folder / "summary.csv").to_json(orient="records")
                ),
            }
        per_window = pd.read_csv(bt / "per_window.csv")
        keep = [c for c in ["start", "level", "sigma", "lot_size"] if c in per_window.columns]
        per_window = per_window.groupby(
            ["option", "hedge_price", "method", "window"], as_index=False
        ).agg(
            {**{c: "first" for c in keep}, "P": "mean", "cost": "mean", "P_rupees_per_lot": "mean"}
        )  # seed-averaged, one row per window and hedger
        breakdowns = pd.read_csv(bt / "breakdowns.csv")
        out["backtest"] = {
            "status": "ready",
            "variants": variants,
            "per_window": json.loads(per_window.to_json(orient="records")),
            "breakdowns": json.loads(breakdowns.to_json(orient="records")),
        }
    else:
        out["backtest"] = {
            "status": "pending",
            "waiting_for": "Kaggle session 2, then scripts/backtest_nifty.py",
        }

    lb = ROOT / "results" / "lookback_benchmark" / "lookback_ww_monitoring.csv"
    out["lookback_benchmark"] = (
        {"status": "ready", "rows": json.loads(pd.read_csv(lb).to_json(orient="records"))}
        if lb.exists()
        else {"status": "pending", "waiting_for": "Kaggle session 2"}
    )
    return out


# ----------------------------------------------------------------------------- repository facts


def repo() -> dict:
    out: dict = {}
    try:
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        per_file: dict = {}
        for line in res.stdout.splitlines():
            m = re.match(r"^(tests/\S+\.py): (\d+)$", line.strip())  # pytest -q summary form
            if m:
                per_file[m.group(1)] = int(m.group(2))
            elif "::" in line:  # one line per test (older pytest)
                f = line.split("::")[0]
                per_file[f] = per_file.get(f, 0) + 1
        out["tests_per_file"] = per_file
        out["tests_collected"] = sum(per_file.values()) or None
    except Exception:  # pragma: no cover - reported, not fatal
        out["tests_collected"] = None
    try:
        out["git"] = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip()
            or None
        )
    except Exception:  # pragma: no cover
        out["git"] = None
    out["git"] = out["git"] or os.environ.get("NDH_GIT")  # exports made outside a checkout
    return out


# ----------------------------------------------------------------------------- weights


def weights(out: Path) -> dict:
    """Every lr = 0.001 model as float32 base64, one file per (method, option, cost)."""
    import torch

    folder = REP / "models"
    index: dict = {}
    files = sorted(folder.glob("*_lr0.001.pt"))
    groups: dict = {}
    for f in files:
        m = re.match(r"(band|feedforward)_(european|lookback)_c(\d+)_s(\d+)_lr0\.001\.pt", f.name)
        method, option, ci, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        groups.setdefault((method, option, ci), {})[seed] = f
    (out / "weights").mkdir(parents=True, exist_ok=True)
    for (method, option, ci), seeds in sorted(groups.items()):
        payload = {"seeds": {}}
        for seed, f in sorted(seeds.items()):
            sd = torch.load(f, map_location="cpu", weights_only=True)
            names = sorted({k.rsplit(".", 1)[0] for k in sd}, key=lambda s: int(s.split(".")[1]))
            shapes, flat = [], []
            for n in names:
                w, b = sd[n + ".weight"].float().numpy(), sd[n + ".bias"].float().numpy()
                shapes.append(list(w.shape))
                flat += [w.ravel(), b.ravel()]
            vec = np.concatenate(flat).astype("<f4")
            payload["shapes"] = shapes
            payload["seeds"][str(seed)] = base64.b64encode(vec.tobytes()).decode()
        key = f"{method}_{option}_c{ci:02d}"
        (out / "weights" / f"{key}.js").write_text(
            "window.NDH_W=window.NDH_W||{};window.NDH_W["
            + json.dumps(key)
            + "]="
            + json.dumps(payload, separators=(",", ":"))
            + ";\n"
        )
        index[key] = sorted(seeds)
    return index


# ------------------------------------------------------------------- fixtures for parity tests


def fixtures(path: Path) -> None:
    """Reference holdings and wealth from the PyTorch code on fixed paths (float64), for the
    dashboard's TypeScript-vs-PyTorch parity test."""
    import torch

    from ndh.experiment import STRIKES
    from ndh.hedgers import FeedForwardHedger, NoTransactionBandHedger, WhalleyWilmottHedger
    from ndh.market import make_time_grid, simulate_gbm
    from ndh.options import OptionSpec
    from ndh.pnl import terminal_wealth

    torch.set_default_dtype(torch.float64)
    grid = make_time_grid(30, 365, "authors")
    gen = torch.Generator().manual_seed(12345)
    prices = simulate_gbm(64, 0.2, grid, generator=gen, dtype=torch.float64)
    costs = sorted(pd.read_csv(REP / "summary.csv").cost.unique())
    cases = []
    for option_kind in OPTIONS:
        option = OptionSpec(option_kind, STRIKES[option_kind])
        payoff = option.payoff(prices)
        for ci in [0, 11, 21]:
            c = float(costs[ci])
            for method in ["band", "feedforward", "whalley_wilmott"]:
                if method == "whalley_wilmott":
                    h = WhalleyWilmottHedger(option, c, 1.0)
                else:
                    cls = NoTransactionBandHedger if method == "band" else FeedForwardHedger
                    h = cls(option)
                    sd = torch.load(
                        REP / "models" / f"{method}_{option_kind}_c{ci:02d}_s0_lr0.001.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    h.load_state_dict(sd)
                    h = h.double()
                with torch.no_grad():
                    hedge = h(prices, grid, 0.2)
                    wealth = terminal_wealth(payoff, prices, hedge, c)
                cases.append(
                    {
                        "option": option_kind,
                        "method": method,
                        "cost_index": ci,
                        "cost": c,
                        "hedge": hedge.tolist(),
                        "wealth": wealth.tolist(),
                    }
                )
        with torch.no_grad():
            d = option.delta(prices, grid, 0.2)
            g = option.gamma(prices, grid, 0.2)
        cases.append(
            {"option": option_kind, "method": "greeks", "delta": d.tolist(), "gamma": g.tolist()}
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "grid": {
                    "n_steps": grid.n_steps,
                    "dt": grid.dt,
                    "maturity": grid.maturity,
                    "times": grid.times.tolist(),
                },
                "sigma": 0.2,
                "prices": prices.tolist(),
                "cases": cases,
            }
        )
        + "\n"
    )


# ----------------------------------------------------------------------------- main


def write_js(out: Path, name: str, obj) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.js").write_text(
        "window.NDH=window.NDH||{};window.NDH["
        + json.dumps(name)
        + "]="
        + json.dumps(obj, separators=(",", ":"), allow_nan=False)
        + ";\n",
        encoding="utf-8",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "dashboard" / "site" / "data")
    p.add_argument("--no-weights", action="store_true")
    p.add_argument("--fixtures", action="store_true")
    args = p.parse_args()

    sources = [
        p
        for p in [
            REP / "summary.csv",
            REP / "results.csv",
            REP / "histories.jsonl",
            ROOT / "docs" / "08-replication.md",
            ROOT / "results" / "calibration" / "windows_calibrated.csv",
            ROOT / "results" / "calibration" / "calibration.md",
            ROOT / "results" / "calibration" / "monthly_spreads.csv",
            ROOT / "results" / "data" / "data_report.md",
        ]
        if p.exists()
    ]
    meta = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "sources": {s.relative_to(ROOT).as_posix(): _sha(s) for s in sources},
        "repo": repo(),
    }
    write_js(args.out, "replication", replication())
    write_js(args.out, "histories", histories())
    write_js(args.out, "findings", findings())
    write_js(args.out, "nifty", nifty())
    if not args.no_weights:
        meta["weights"] = weights(args.out)
    write_js(args.out, "meta", meta)
    if args.fixtures:
        fixtures(ROOT / "dashboard" / "tests" / "fixtures.json")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
