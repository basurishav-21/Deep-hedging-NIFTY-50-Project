"""Phase 11: write every results section of the repository from the result files.

    python scripts/make_report.py            (after unzipping a Kaggle results.zip into results/)

Reads whatever exists of:
  results/replication_authors_grid/   Kaggle session 1 (Phase 8): summary.csv, results.csv,
                                      histories.jsonl (from scripts/make_figures.py)
  results/replication_driftfree_grid/ Kaggle session 3 (optional): the same, without the drift
  results/nifty_sim/                  Kaggle session 2 (Phase 9): summary.csv
  results/lookback_benchmark/         Kaggle session 2: lookback_ww_monitoring.csv
  results/backtest/                   scripts/backtest_nifty.py (Phase 10): summary.csv,
                                      comparisons.csv and the variant folders

and rewrites the blocks between <!-- REPORT:<NAME>:START --> and <!-- REPORT:<NAME>:END --> in
README.md, docs/08-replication.md, docs/09-calibration.md and docs/10-backtest.md. Anything
missing is reported as pending, so the script can run after every session.

Every verdict follows a rule fixed before the results were seen (README, "How the results are
judged"); the rules are the constants and functions below, so the judgement is reproducible.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_NO_HEDGE = 0.022675  # Table B2, band network at the highest costs (it stops hedging)
PAPER_PLATEAU_COST = 1.5e-3  # Table B1 repeats one value from about this cost
LABEL = {
    "band": "No-transaction band network",
    "feedforward": "Feed-forward network",
    "whalley_wilmott": "Whalley-Wilmott",
    "delta": "Black-Scholes delta",
    "no_hedge": "No hedge",
}

# ----------------------------------------------------------------------------- the rules

Z = 2.0  # "within error" = within 2 standard errors (about 95%)
REPRODUCED, MOSTLY = 0.8, 0.5  # share of table cells within error


def _figures():
    """scripts/make_figures.py as a module (its p(0) and scaling-slope functions)."""
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def se(sd, n):
    return np.asarray(sd, dtype=float) / np.sqrt(np.maximum(np.asarray(n, dtype=float), 1))


def band_vs_feedforward(summary: pd.DataFrame, option: str) -> dict:
    """Claim 1: the band network's loss is at most the feed-forward network's, cost by cost."""
    s = summary[summary.option == option]
    b = s[s.method == "band"].set_index("cost_index")
    f = s[s.method == "feedforward"].set_index("cost_index")
    common = b.index.intersection(f.index)
    if not len(common):
        return {}
    gap = f.loc[common, "loss"] - b.loc[common, "loss"]  # > 0: band better
    err = np.sqrt(
        se(b.loc[common, "loss_sd"], b.loc[common, "seeds"]) ** 2
        + se(f.loc[common, "loss_sd"], f.loc[common, "seeds"]) ** 2
    )
    better = int((gap >= 0).sum())
    clearly_better = int((gap > Z * err).sum())
    clearly_worse = int((gap < -Z * err).sum())
    n = len(common)
    if better >= 0.9 * n and clearly_worse == 0:
        verdict = "holds"
    elif clearly_worse == 0:
        verdict = "holds partly (never clearly worse)"
    else:
        verdict = "does not hold"
    return {
        "n": n,
        "better": better,
        "clearly_better": clearly_better,
        "clearly_worse": clearly_worse,
        "verdict": verdict,
    }


def against_paper(summary: pd.DataFrame, table: pd.DataFrame, option: str, what: str) -> dict:
    """Claim 2: share of the paper's table cells we reproduce within 2 standard errors."""
    rows = []
    for _, prow in table.iterrows():
        match = np.isclose(summary.cost, prow.cost, rtol=0, atol=6e-7)
        for method in ["band", "feedforward", "whalley_wilmott"]:
            ours = summary[match & (summary.option == option) & (summary.method == method)]
            if not len(ours):
                continue
            o = ours.iloc[0]
            err = math.sqrt(
                float(se(o[f"{what}_sd"], o.seeds)) ** 2 + float(se(prow[f"{method}_sd"], 5)) ** 2
            )
            rows.append(
                {
                    "method": method,
                    "cost": prow.cost,
                    "diff": o[what] - prow[method],
                    "within": abs(o[what] - prow[method]) <= Z * err,
                }
            )
    if not rows:
        return {}
    d = pd.DataFrame(rows)
    out = {"n": len(d), "within": int(d.within.sum())}
    out["by_method"] = {
        m: (int(g.within.sum()), len(g), float(g["diff"].abs().max()))
        for m, g in d.groupby("method")
    }
    share = out["within"] / out["n"]
    out["verdict"] = (
        "reproduced within error"
        if share >= REPRODUCED
        else "mostly reproduced"
        if share >= MOSTLY
        else "not reproduced within error"
    )
    return out


def plateau(summary: pd.DataFrame, option: str, tol: float = 2e-5) -> dict:
    """Claim 3: from which cost on the band network's price stops changing (it stops hedging)."""
    b = summary[(summary.option == option) & (summary.method == "band")].sort_values("cost")
    if len(b) < 3:
        return {}
    prices = b.price.to_numpy()
    start = None
    for i in range(len(prices) - 2):
        if np.ptp(prices[i:]) <= tol:
            start = i
            break
    if start is None:
        return {"found": False}
    return {
        "found": True,
        "cost": float(b.cost.iloc[start]),
        "level": float(prices[start:].mean()),
    }


CONVERGED = 1e-4  # "converged": within this of the better network's final loss (batch noise ~3e-5)


def iterations_to_reach(curve: np.ndarray, target: float, window: int = 20) -> int | None:
    """First iteration at which the ``window``-iteration average loss is at or below ``target``."""
    c = pd.Series(curve).rolling(window, min_periods=window).mean().to_numpy()
    hit = np.nonzero(c <= target)[0]
    return int(hit[0] + 1) if len(hit) else None


def convergence(histories: list[dict], option: str, cost: float, lr: float) -> dict:
    """Claim 4 at one cost: iterations each network needs (seed-averaged curves) to come within
    CONVERGED of the better network's final loss (mean of its last 50 iterations)."""
    curves = {}
    for method in ["band", "feedforward"]:
        runs = [
            np.array(h["loss"])
            for h in histories
            if h["option"] == option
            and h["method"] == method
            and math.isclose(h["cost"], cost, rel_tol=1e-6)
            and math.isclose(h["lr"], lr)
        ]
        if runs:
            curves[method] = np.mean(np.vstack(runs), axis=0)
    if len(curves) < 2:
        return {}
    target = min(c[-50:].mean() for c in curves.values()) + CONVERGED
    out = {m: iterations_to_reach(c, target) for m, c in curves.items()}
    out["iterations"] = len(next(iter(curves.values())))
    return out


def comparison_verdict(low: float, high: float) -> str:
    """Backtest rule: the 95% interval of (band - other) decides."""
    if high < 0:
        return "band network clearly less risky"
    if low > 0:
        return "band network clearly more risky"
    return "no clear difference"


# ----------------------------------------------------------------------------- sections


def fmt(x, d=6):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def replication_section(folder: Path, driftfree: Path) -> str:
    if not (folder / "summary.csv").exists():
        return (
            '*Pending: Kaggle session 1 (`SESSION = "replication"`). Unzip its `results.zip` '
            "into `results/`, run `python scripts/make_figures.py --results "
            "results/replication_authors_grid`, then `python scripts/make_report.py`.*"
        )
    from ndh.paper_values import table_b1_loss, table_b2_price

    mf = _figures()
    summary = pd.read_csv(folder / "summary.csv")
    cfg = json.loads((folder / "config_used.json").read_text())
    histories = (
        [json.loads(x) for x in (folder / "histories.jsonl").read_text().splitlines()]
        if (folder / "histories.jsonl").exists()
        else []
    )
    lr = cfg["training"]["lr"]
    lines = [
        f"Run: {int(summary.seeds.max())} seeds per cell, "
        f"{summary.cost_index.nunique()} costs, both options (`{folder.as_posix()}`).",
        "",
        "| Paper's claim | Rule (fixed in advance) | Result | Verdict |",
        "| --- | --- | --- | --- |",
    ]
    for option in ["european", "lookback"]:
        c1 = band_vs_feedforward(summary, option)
        if c1:
            lines.append(
                f"| {option.capitalize()}: band network has the lowest loss (highest utility) "
                f"| band ≤ feed-forward at ≥ 90% of costs and never worse by > 2 standard errors "
                f"| lower at {c1['better']}/{c1['n']} costs, clearly lower at "
                f"{c1['clearly_better']}, clearly higher at {c1['clearly_worse']} "
                f"| {c1['verdict']} |"
            )
    for table, what, option, name in [
        (table_b1_loss(), "loss", "european", "Table B1 (European loss)"),
        (table_b2_price(), "price", "european", "Table B2 (European price)"),
    ]:
        c2 = against_paper(summary, table, option, what)
        if c2:
            per = "; ".join(
                f"{LABEL[m]} {w}/{n} (largest gap {g:.6f})"
                for m, (w, n, g) in c2["by_method"].items()
            )
            lines.append(
                f"| Numbers match {name} | ≥ 80% of cells within 2 standard errors "
                f"| {c2['within']}/{c2['n']} cells: {per} | {c2['verdict']} |"
            )
    for option in ["european", "lookback"]:
        p = plateau(summary, option)
        late = "holds, at a higher cost than the paper"
        if p and not p.get("found"):
            lines.append(
                f"| {option.capitalize()}: it learns not to hedge at high cost | band price flat "
                f"(within 2×10⁻⁵) from some cost on | no flat region found | does not hold |"
            )
        if p.get("found"):
            extra = (
                f"; level {p['level']:.6f} (paper {PAPER_NO_HEDGE}, drift-free exact 0.022665, "
                f"with the notebook's drift 0.022608)"
                if option == "european"
                else ""
            )
            lines.append(
                f"| {option.capitalize()}: it learns not to hedge at high cost "
                f"| band price flat (within 2×10⁻⁵) from some cost on; paper: from about "
                f"{PAPER_PLATEAU_COST:.1e} | flat from c = {p['cost']:.2e}{extra} "
                f"| {'holds' if p['cost'] <= 4 * PAPER_PLATEAU_COST else late} |"
            )
    costs = sorted(summary.cost.unique())
    for option in ["european", "lookback"]:
        for ci in [11, 21]:
            if ci >= len(costs):
                continue
            conv = convergence(histories, option, costs[ci], lr)
            if conv:
                n = conv["iterations"]
                band, ff = conv["band"], conv["feedforward"]
                faster = band is not None and (ff is None or band < ff)
                show = {
                    k: (f"{v}" if v is not None else f"not within {n}") for k, v in conv.items()
                }
                lines.append(
                    f"| {option.capitalize()}, c = {costs[ci]:.1e}: band network trains faster "
                    f"| fewer iterations for the 20-iteration average loss to come within 10⁻⁴ of "
                    f"the better network's final loss | band {show['band']}, feed-forward "
                    f"{show['feedforward']} | {'holds' if faster else 'does not hold'} |"
                )
    p0 = mf.p_zero(summary, "european")
    for method in ["band", "feedforward", "whalley_wilmott"]:
        k = mf.scaling_slope(summary, "european", method, p0)
        if not math.isnan(k):
            ok = abs(k - 2 / 3) <= 0.15
            lines.append(
                f"| European, {LABEL[method]}: price spread grows like c^(2/3) "
                f"| fitted exponent for c ≤ e⁻⁷ within 2/3 ± 0.15 | {k:.2f} "
                f"| {'holds' if ok else 'does not hold'} |"
            )
    lines += [
        "",
        f"Every cell, ours against the paper's: `{(folder / 'comparison.md').as_posix()}`. "
        f"Figures: `{(folder / 'fig2_european.png').as_posix()}` (Fig. 2), `fig3_bands.png` "
        "(Fig. 3), `fig4_european.png` (Fig. 4), `fig5_lookback.png` and `fig6_lookback.png` "
        "(Figs. 5-6), `figA1_lr*.png` (Fig. A1).",
        "",
    ]
    lines += driftfree_section(folder, driftfree)
    return "\n".join(lines)


def driftfree_section(main: Path, driftfree: Path) -> list[str]:
    head = ["**With and without the notebook's drift (docs/08 section 6.1)**", ""]
    if not (driftfree / "summary.csv").exists():
        return head + [
            '*Pending: optional Kaggle session 3 (`SESSION = "driftfree"`).*',
            "",
        ]
    from ndh.paper_values import table_b2_price

    rows = []
    for name, folder in [("notebook's drift (main run)", main), ("drift-free", driftfree)]:
        s = pd.read_csv(folder / "summary.csv")
        c2 = against_paper(s, table_b2_price(), "european", "price")
        p = plateau(s, "european")
        rows.append(f"| {name} | {c2.get('within', 0)}/{c2.get('n', 0)} | {fmt(p.get('level'))} |")
    return head + [
        "| Simulation | Table B2 cells within 2 standard errors | Band network's no-hedge level "
        f"(paper {PAPER_NO_HEDGE}) |",
        "| --- | --- | --- |",
        *rows,
        "",
        "The run with more cells within error is the closer match to how the paper's tables were "
        "made.",
        "",
    ]


def lookback_section(folder: Path) -> str:
    path = folder / "lookback_ww_monitoring.csv"
    if not path.exists():
        return '*Pending: Kaggle session 2 (`SESSION = "nifty"`) runs this benchmark.*'
    from ndh.paper_values import table_b4_price

    r = pd.read_csv(path)
    mean = r.groupby(["monitoring", "cost"]).price.mean().unstack(0)
    paper = table_b4_price()
    lines = [
        "| Cost c | Paper (Table B4) | Ours, continuous greeks | Ours, daily greeks |",
        "| --- | --- | --- | --- |",
    ]
    gaps = {"continuous": [], "daily": []}
    for cost, row in mean.iterrows():
        m = paper[np.isclose(paper.cost, cost, rtol=0, atol=6e-7)]
        p = float(m.whalley_wilmott.iloc[0]) if len(m) else float("nan")
        for k in gaps:
            gaps[k].append(abs(row.get(k, np.nan) - p))
        lines.append(
            f"| {cost:.2e} | {fmt(p)} | {fmt(row.get('continuous'))} | {fmt(row.get('daily'))} |"
        )
    cont, daily = np.nanmean(gaps["continuous"]), np.nanmean(gaps["daily"])
    closer = "daily" if daily < cont else "continuous"
    lines += [
        "",
        f"Mean distance to the paper: continuous {cont:.6f}, daily {daily:.6f}. Closer: the "
        f"{closer} greeks.",
    ]
    return "\n".join(lines)


def nifty_sim_section(folder: Path, cfg_path: Path) -> str:
    if not (folder / "summary.csv").exists():
        return '*Pending: Kaggle session 2 (`SESSION = "nifty"`).*'
    summary = pd.read_csv(folder / "summary.csv")
    import yaml

    marks = yaml.safe_load(cfg_path.read_text()).get("nifty_costs", []) if cfg_path.exists() else []
    lines = [
        "The paper's experiment rerun with NIFTY's volatility (median σ) and 21-trading-day "
        "months, over the paper's 22 costs.",
        "",
        "| Option | Band ≤ feed-forward (loss) | Clearly lower | Clearly higher | Verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for option in ["european", "lookback"]:
        c1 = band_vs_feedforward(summary, option)
        if c1:
            lines.append(
                f"| {option.capitalize()} | {c1['better']}/{c1['n']} | {c1['clearly_better']} "
                f"| {c1['clearly_worse']} | {c1['verdict']} |"
            )
    if marks:
        lines += [
            "",
            "Prices at the grid cost nearest each tax period's real NIFTY cost (base case):",
            "",
            "| NIFTY cost | Grid cost | "
            + " | ".join(LABEL[m] for m in LABEL if m in set(summary.method))
            + " |",
            "| --- | --- | " + " | ".join("---" for m in LABEL if m in set(summary.method)) + " |",
        ]
        eu = summary[summary.option == "european"]
        grid = np.array(sorted(eu.cost.unique()))
        positive = grid[grid > 0]
        for c in marks:
            g = positive[np.argmin(np.abs(np.log(positive) - np.log(c)))]
            row = eu[np.isclose(eu.cost, g)].set_index("method").price
            cells = " | ".join(fmt(row.get(m)) for m in LABEL if m in set(summary.method))
            lines.append(f"| {c:.2e} | {g:.2e} | {cells} |")
    lines += ["", f"Figures: `{(folder / 'fig2_european.png').as_posix()}` and the others there."]
    return "\n".join(lines)


def backtest_section(folder: Path) -> str:
    if not (folder / "comparisons.csv").exists():
        return (
            "*Pending: after Kaggle session 2, unzip `results.zip` into `results/` and run "
            "`python scripts/backtest_nifty.py`, then `python scripts/make_report.py`.*"
        )
    comp = pd.read_csv(folder / "comparisons.csv")
    summ = pd.read_csv(folder / "summary.csv")
    lines = [
        "Main case: base spread, realised σ, non-overlapping months. Risk = ρ(P) across months; "
        "differences are band network minus the other hedger (negative: band less risky), with "
        "95% paired bootstrap intervals.",
        "",
        "| Option | Hedge price | Versus | Difference | 95% interval | Verdict |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in comp.iterrows():
        lines.append(
            f"| {r.option} | {r.hedge_price} | {LABEL[r.versus]} | {r.difference:+.6f} "
            f"| [{r.low:+.6f}, {r.high:+.6f}] | {comparison_verdict(r.low, r.high)} |"
        )
    lines += [
        "",
        "Average outcome per month in rupees per lot (spot hedge):",
        "",
        "| Option | Hedger | Mean P, Rs/lot | Std P, Rs/lot | Mean cost, Rs/lot |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, r in summ[summ.hedge_price == "spot"].iterrows():
        lines.append(
            f"| {r.option} | {LABEL[r.method]} | {r.mean_rupees:,.0f} | {r.std_rupees:,.0f} "
            f"| {r.cost_rupees:,.0f} |"
        )
    robust = folder / "robustness.md"
    if robust.exists():
        lines += [
            "",
            f"The same comparisons under every variant (stress spread, VIX σ, overlapping "
            f"months): `{robust.as_posix()}`.",
        ]
    return "\n".join(lines)


def headline(results: Path) -> str:
    """The README's short results block."""
    parts = []
    rep = results / "replication_authors_grid" / "summary.csv"
    if rep.exists():
        s = pd.read_csv(rep)
        c1 = band_vs_feedforward(s, "european")
        from ndh.paper_values import table_b2_price

        c2 = against_paper(s, table_b2_price(), "european", "price")
        parts.append(
            f"- **Replication (paper §5):** the band network's loss is at most the feed-forward "
            f"network's at {c1.get('better', 0)}/{c1.get('n', 0)} costs (European; verdict: "
            f"{c1.get('verdict', 'n/a')}); {c2.get('within', 0)}/{c2.get('n', 0)} cells of Table "
            f"B2 reproduced within 2 standard errors ({c2.get('verdict', 'n/a')}). "
            "Details: [docs/08](docs/08-replication.md#5-results)."
        )
    else:
        parts.append("- **Replication (paper §5):** pending (Kaggle session 1).")
    ns = results / "nifty_sim" / "summary.csv"
    if ns.exists():
        c1 = band_vs_feedforward(pd.read_csv(ns), "european")
        parts.append(
            f"- **NIFTY-calibrated simulation:** band network's loss at most the feed-forward's "
            f"at {c1.get('better', 0)}/{c1.get('n', 0)} costs ({c1.get('verdict', 'n/a')}). "
            "Details: [docs/09](docs/09-calibration.md)."
        )
    else:
        parts.append("- **NIFTY-calibrated simulation:** pending (Kaggle session 2).")
    bt = results / "backtest" / "comparisons.csv"
    if bt.exists():
        c = pd.read_csv(bt)
        main = c[(c.option == "european") & (c.hedge_price == "spot")]
        verdicts = "; ".join(
            f"vs {LABEL[r.versus]}: {comparison_verdict(r.low, r.high)}" for _, r in main.iterrows()
        )
        months = pd.read_csv(results / "backtest" / "summary.csv").windows.max()
        parts.append(
            f"- **Backtest on {months:.0f} "
            f"real NIFTY months (European, spot hedge):** {verdicts}. "
            "Details: [docs/10](docs/10-backtest.md)."
        )
    else:
        parts.append("- **Backtest on real NIFTY months:** pending (after Kaggle session 2).")
    figs = [
        (
            "Replication, European (paper Fig. 2)",
            "results/replication_authors_grid/fig2_european.png",
        ),
        ("Backtest, European", "results/backtest/fig_backtest_european.png"),
    ]
    for title, f in figs:
        if (results.parent / f).exists():
            parts += ["", f"![{title}]({f})"]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- writing


def fill(path: Path, name: str, content: str) -> bool:
    """Replace the block between the REPORT markers ``name`` in ``path``; False if absent."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"(<!-- REPORT:{name}:START -->\n)(.*?)(\n<!-- REPORT:{name}:END -->)", re.DOTALL
    )
    if not pattern.search(text):
        return False
    path.write_text(
        pattern.sub(lambda m: m.group(1) + content + m.group(3), text), encoding="utf-8"
    )
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    p.add_argument("--root", default=str(ROOT), help="repository root (for the docs)")
    args = p.parse_args()
    results, root = Path(args.results), Path(args.root)
    blocks = {
        ("README.md", "HEADLINE"): headline(results),
        ("docs/08-replication.md", "REPLICATION"): replication_section(
            results / "replication_authors_grid", results / "replication_driftfree_grid"
        ),
        ("docs/08-replication.md", "LOOKBACK"): lookback_section(results / "lookback_benchmark"),
        ("docs/09-calibration.md", "NIFTYSIM"): nifty_sim_section(
            results / "nifty_sim", root / "configs/nifty_sim.yaml"
        ),
        ("docs/10-backtest.md", "BACKTEST"): backtest_section(results / "backtest"),
    }
    for (doc, name), content in blocks.items():
        ok = fill(root / doc, name, content)
        state = "pending" if content.startswith("*Pending") or "pending (" in content else "filled"
        print(f"{doc} [{name}]: {state if ok else 'markers not found'}")


if __name__ == "__main__":
    main()
