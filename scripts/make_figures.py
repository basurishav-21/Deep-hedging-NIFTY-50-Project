"""Phase 8: turn a sweep's results into the paper's figures and comparison tables.

    python scripts/make_figures.py --results results/replication_authors_grid

Reads <results>/results.csv, histories.jsonl and models/ (from scripts/run_sweep.py) and writes,
into the same folder:
  fig2_european.png / fig5_lookback.png   utility and price spread vs cost      (paper Figs 2, 5)
  fig4_european.png / fig6_lookback.png   learning curves at small / large cost (paper Figs 4, 6)
  fig3_bands.png                          bands vs log-moneyness at T - t = 15 days (paper Fig 3)
  figA1_lr*.png                           learning curves at other learning rates   (paper Fig A1)
  comparison.md                           our numbers next to Tables B1, B2, B4, the paper's
                                          claims checked one by one, and the c^(2/3) scaling fit
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from ndh.config import cost_grid  # noqa: E402
from ndh.diagnostics import band_vs_log_moneyness  # noqa: E402
from ndh.experiment import STRIKES, make_hedger  # noqa: E402
from ndh.market import make_time_grid  # noqa: E402
from ndh.options import OptionSpec  # noqa: E402
from ndh.paper_values import table_b1_loss, table_b2_price, table_b4_price  # noqa: E402

# categorical palette, fixed order (validated: CVD-safe; markers give secondary encoding)
STYLE = {
    "band": {"color": "#257de0", "marker": "o", "label": "No-transaction band network"},
    "feedforward": {"color": "#f47230", "marker": "s", "label": "Feed-forward network"},
    "whalley_wilmott": {"color": "#00b894", "marker": "^", "label": "Asymptotic (Whalley-Wilmott)"},
}
INK, GRID = "#333333", "#e6e6e6"
SMALL_COST_INDEX, LARGE_COST_INDEX = 11, 21  # c = 5.5e-4 and 6.7e-3 (Figs 4 and 6)
plt.rcParams.update(
    {
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "lines.linewidth": 2,
    }
)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over seeds for each option, method and cost."""
    g = results.groupby(["option", "method", "cost_index", "cost"])
    out = g.agg(
        loss=("loss", "mean"),
        loss_sd=("loss", "std"),
        price=("price", "mean"),
        price_sd=("price", "std"),
        seeds=("seed", "count"),
    ).reset_index()
    return out.fillna({"loss_sd": 0.0, "price_sd": 0.0})


def p_zero(summary: pd.DataFrame, option: str) -> float:
    """Section 5.1: p(0) is the common value from the Black-Scholes delta hedge, i.e. the
    Whalley-Wilmott hedger at c = 0 (its band has zero width there)."""
    row = summary[
        (summary.option == option)
        & (summary.method == "whalley_wilmott")
        & (summary.cost_index == 0)
    ]
    return float(row["price"].iloc[0]) if len(row) else float("nan")


def figure_utility_and_spread(summary, option, path, title_prefix, marks=()):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, c in enumerate(marks):  # NIFTY's real cost in each tax period (Phase 9)
        for ax in (a, b):
            ax.axvline(
                c,
                color="#9c9c9c",
                linewidth=1,
                linestyle=":",
                label="NIFTY cost periods" if i == 0 and ax is a else None,
            )
    p0 = p_zero(summary, option)
    for method, st in STYLE.items():
        s = summary[(summary.option == option) & (summary.method == method) & (summary.cost > 0)]
        if not len(s):
            continue
        kw = {"color": st["color"], "marker": st["marker"], "markersize": 5, "label": st["label"]}
        a.errorbar(s.cost, -s.loss, yerr=s.loss_sd, capsize=2, **kw)
        b.errorbar(s.cost, s.price - p0, yerr=s.price_sd, capsize=2, **kw)
    a.set(
        xscale="log",
        xlabel="Cost rate c",
        ylabel="Expected utility  −E[exp(−P)]  (higher is better)",
        title=f"{title_prefix}: utility",
    )
    b.set(
        xscale="log",
        yscale="log",
        xlabel="Cost rate c",
        ylabel="Price spread  p(c) − p(0)",
        title=f"{title_prefix}: price spread (lower is cheaper)",
    )
    a.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_learning(histories, option, costs, path, title_prefix, lr):
    histories = [h for h in histories if math.isclose(h["lr"], lr)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ci in zip(axes, [SMALL_COST_INDEX, LARGE_COST_INDEX], strict=True):
        if ci >= len(costs):  # a shorter cost grid (e.g. a test config): leave the panel empty
            continue
        c = costs[ci]
        for method in ["band", "feedforward"]:
            runs = [
                h["loss"]
                for h in histories
                if h["option"] == option and h["method"] == method and math.isclose(h["cost"], c)
            ]
            if not runs:
                continue
            curve = np.mean(np.array(runs), axis=0)
            ax.plot(
                np.arange(1, len(curve) + 1),
                curve,
                color=STYLE[method]["color"],
                label=STYLE[method]["label"],
            )
        ax.set(
            xlabel="Training iterations (Monte Carlo simulations)",
            ylabel="Training loss E[exp(−P)]",
            title=f"{title_prefix}, c = {c:.1e}, learning rate {lr:g}",
        )
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_bands(models: Path, cfg: dict, costs, path):
    grid = make_time_grid(
        cfg["market"]["maturity_days"], cfg["market"]["days_per_year"], cfg["market"]["time_grid"]
    )
    sigma = cfg["market"]["sigma"]
    option = OptionSpec("european", STRIKES["european"])
    lm = torch.linspace(-0.1, 0.1, 101)
    step = 15  # time to maturity T - t = 15/365 on both grids
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ci in zip(axes, [1, LARGE_COST_INDEX], strict=True):
        if ci >= len(costs):  # a shorter cost grid (e.g. a test config): leave the panel empty
            continue
        c = costs[ci]
        files = sorted(models.glob(f"band_european_c{ci:02d}_s0_*.pt"))
        if files:
            net = make_hedger("band", option, cfg, c)
            net.load_state_dict(torch.load(files[0]))
            lo, hi, delta = band_vs_log_moneyness(net, grid, sigma, lm, step)
            ax.fill_between(
                lm, lo, hi, color=STYLE["band"]["color"], alpha=0.25, label=STYLE["band"]["label"]
            )
        ww = make_hedger("whalley_wilmott", option, cfg, c)
        lo, hi, delta = band_vs_log_moneyness(ww, grid, sigma, lm, step)
        ax.plot(
            lm,
            lo,
            color=STYLE["whalley_wilmott"]["color"],
            linestyle="--",
            label=STYLE["whalley_wilmott"]["label"],
        )
        ax.plot(lm, hi, color=STYLE["whalley_wilmott"]["color"], linestyle="--")
        ax.plot(lm, delta, color=INK, linewidth=1.5, label="Black-Scholes delta")
        ax.set(
            xlabel="Log-moneyness log(S/K)",
            ylabel="Hedge ratio (shares)",
            title=f"No-transaction band, European, c = {c:.1e}, T − t = 15 days",
        )
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


SCALING_MAX_COST = math.exp(-7.0)  # "small c" for the c^(2/3) fit


def scaling_slope(summary, option, method, p0, max_cost=SCALING_MAX_COST) -> float:
    """Fitted exponent of p(c) - p(0) ~ c^k for small c (the paper expects k close to 2/3)."""
    s = summary[
        (summary.option == option)
        & (summary.method == method)
        & (summary.cost > 0)
        & (summary.cost <= max_cost)
    ]
    y = s.price - p0
    ok = y > 0
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(s.cost[ok]), np.log(y[ok]), 1)[0])


def comparison_markdown(summary, time_grid: str) -> str:
    lines = ["# Replication vs the paper", ""]
    if time_grid == "authors_driftfree":
        lines += [
            "Run on the authors' 28-step grid without their notebook's drift (docs/08, section "
            "6.1): the paper's tables appear to come from this version.",
            "",
        ]
    elif time_grid != "authors":
        lines += [
            "Run on the paper's stated 30-step grid. The paper's tables come from the authors' "
            "28-step grid, so expect systematic differences; compare shapes, not digits.",
            "",
        ]
    for option, table, what in [
        ("european", table_b1_loss(), "loss"),
        ("european", table_b2_price(), "price"),
        ("lookback", table_b4_price(), "price"),
    ]:
        name = (
            {"loss": "Table B1 (European, loss = −utility)", "price": "Table B2 (European, price)"}[
                what
            ]
            if option == "european"
            else "Table B4 (lookback, price)"
        )
        lines += [
            f"## {name}",
            "",
            "| c | Method | Ours | Paper | Difference | Paper ± |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for _, prow in table.iterrows():
            # the paper prints costs to 6 decimals: match each row to our run of that cost
            match = np.isclose(summary.cost, prow.cost, rtol=0, atol=6e-7)
            for method in STYLE:
                ours = summary[match & (summary.option == option) & (summary.method == method)]
                if not len(ours):
                    continue
                val = float(ours[what].iloc[0])
                lines.append(
                    f"| {prow.cost:.6f} | {method} | {val:.6f} | {prow[method]:.6f} | "
                    f"{val - prow[method]:+.6f} | {prow[method + '_sd']:.6f} |"
                )
        lines.append("")
    lines += ["## The paper's claims, checked", ""]
    for option in ["european", "lookback"]:
        s = summary[summary.option == option]
        band, ff = (
            s[s.method == "band"].set_index("cost_index"),
            s[s.method == "feedforward"].set_index("cost_index"),
        )
        common = band.index.intersection(ff.index)
        if len(common):
            wins = int((band.loc[common, "loss"] <= ff.loc[common, "loss"]).sum())
            cheaper = int((band.loc[common, "price"] <= ff.loc[common, "price"]).sum())
            lines.append(
                f"- {option}: band network loss ≤ feed-forward at {wins}/{len(common)} costs; "
                f"price ≤ feed-forward at {cheaper}/{len(common)} costs"
            )
        p0 = p_zero(summary, option)
        for method in STYLE:
            k = scaling_slope(summary, option, method, p0)
            if not math.isnan(k):
                lines.append(
                    f"- {option}, {method}: fitted exponent of p(c) − p(0) for c ≤ e⁻⁷ "
                    f"= {k:.2f} (paper: about 2/3)"
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", required=True)
    args = p.parse_args()
    out = Path(args.results)
    cfg = json.loads((out / "config_used.json").read_text())
    costs = cost_grid(cfg)
    results = pd.read_csv(out / "results.csv")
    results = results[np.isclose(results.lr, cfg["training"]["lr"])]  # Appendix A runs kept apart
    summary = summarise(results)
    histories = (
        [json.loads(line) for line in (out / "histories.jsonl").read_text().splitlines()]
        if (out / "histories.jsonl").exists()
        else []
    )

    marks = cfg.get("nifty_costs", [])
    figure_utility_and_spread(
        summary, "european", out / "fig2_european.png", "European option", marks
    )
    figure_utility_and_spread(
        summary, "lookback", out / "fig5_lookback.png", "Lookback option", marks
    )
    lr = cfg["training"]["lr"]
    figure_learning(histories, "european", costs, out / "fig4_european.png", "European", lr)
    figure_learning(histories, "lookback", costs, out / "fig6_lookback.png", "Lookback", lr)
    for other in sorted({h["lr"] for h in histories} - {lr}):  # Appendix A, Figure A1
        figure_learning(
            histories, "european", costs, out / f"figA1_lr{other:g}.png", "European", other
        )
    figure_bands(out / "models", cfg, costs, out / "fig3_bands.png")
    (out / "comparison.md").write_text(
        comparison_markdown(summary, cfg["market"]["time_grid"]), encoding="utf-8"
    )
    summary.to_csv(out / "summary.csv", index=False)
    print(f"wrote figures, summary.csv and comparison.md to {out}")


if __name__ == "__main__":
    main()
