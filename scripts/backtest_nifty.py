"""Phase 10: run every hedger on the real NIFTY windows and write the backtest report.

    python scripts/backtest_nifty.py
    python scripts/backtest_nifty.py --models results/nifty_backtest/models --bootstrap 5000

Needs (all on the laptop):
  data/processed/nifty_daily.csv, nifty_futures.csv   from scripts/build_data.py
  configs/nifty_backtest.yaml                         from scripts/calibrate_nifty.py
  <models>/*.pt    the networks trained on Kaggle (SESSION = "nifty"), unzipped from results.zip

Runs four variants (docs/10-backtest.md): main, stress_spread, vix_sigma, overlapping.
The main variant writes to results/backtest/, each other one to results/backtest/<variant>/,
and results/backtest/robustness.md sets the band network's comparisons side by side.

Each folder holds:
  backtest.md        the report: overall table, paired comparisons with 95% bootstrap intervals,
                     breakdowns by tax period, volatility and COVID, all in normalised units and
                     in rupees per lot
  summary.csv        one row per option x hedge price x method
  comparisons.csv    band network minus each other hedger, with intervals
  breakdowns.csv     the same metrics within each group of windows
  per_window.csv     every window x method x seed: final wealth, costs, turnover, rupees
  fig_backtest_<option>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ndh.backtest import (  # noqa: E402
    METHODS,
    NETWORKS,
    FuturesBook,
    bootstrap_difference,
    futures_legs,
    groups,
    hedge_windows,
    make_windows,
    summarize,
    wealth_futures,
    wealth_spot,
)
from ndh.config import load_config  # noqa: E402
from ndh.data.rules import load_rules  # noqa: E402
from ndh.experiment import STRIKES  # noqa: E402
from ndh.market import make_time_grid  # noqa: E402
from ndh.options import OptionSpec  # noqa: E402
from ndh.units import to_rupees_per_lot  # noqa: E402

VARIANTS = {
    "main": {},
    "stress_spread": {"spread_case": "stress"},
    "vix_sigma": {"sigma_source": "vix"},
    "overlapping": {"step": 5},
}
VARIANT_TEXT = {
    "main": "main: base half spread (half a tick), realised sigma, non-overlapping windows",
    "stress_spread": "stress spread: half spread 0.5 index points, networks trained for it",
    "vix_sigma": "VIX sigma: India VIX at the start instead of realised volatility",
    "overlapping": "overlapping: a window every 5 trading days (block bootstrap, block 5)",
}

LABEL = {
    "band": "No-transaction band network",
    "feedforward": "Feed-forward network",
    "whalley_wilmott": "Whalley-Wilmott",
    "delta": "Black-Scholes delta",
    "no_hedge": "No hedge",
}
COLOUR = {
    "band": "#257de0",
    "feedforward": "#f47230",
    "whalley_wilmott": "#00b894",
    "delta": "#6b7280",
    "no_hedge": "#b8bcc4",
}


def load_inputs(args):
    cfg = load_config(args.config)
    daily = pd.read_csv(Path(args.data) / "nifty_daily.csv", parse_dates=["date"])
    daily["date"] = daily["date"].dt.date
    futures = pd.read_csv(Path(args.data) / "nifty_futures.csv", parse_dates=["date", "expiry"])
    futures["date"], futures["expiry"] = futures["date"].dt.date, futures["expiry"].dt.date
    return cfg, daily, FuturesBook(futures)


def run(args, cfg, daily, book, variant: str = "main"):
    """Hedge every window of one variant with every method; returns (per-window rows, windows)."""
    rules = load_rules()
    m = cfg["market"]
    windows = make_windows(
        daily, rules, cfg["periods"], length=m["maturity_days"], **VARIANTS[variant]
    )
    grid = make_time_grid(m["maturity_days"], m["days_per_year"], m["time_grid"])
    legs = [
        futures_legs(book, d, lvl)
        for d, lvl in zip(windows.dates, windows.table["level"], strict=True)
    ]
    seeds = args.seeds or cfg["seeds"]
    rows = []
    for kind in args.options:
        option = OptionSpec(kind, STRIKES[kind])
        for method in METHODS:
            for seed in seeds if method in NETWORKS else [0]:
                hedge = hedge_windows(method, option, windows, grid, cfg, args.models, seed)
                for source, result in [
                    ("spot", wealth_spot(option, windows.prices, hedge, windows.cost)),
                    ("futures", wealth_futures(option, windows.prices, hedge, windows.cost, legs)),
                ]:
                    part = windows.table.copy()
                    part["option"], part["method"], part["seed"] = kind, method, seed
                    part["hedge_price"] = source
                    part["window"] = np.arange(len(part))
                    for key, value in result.items():
                        part[key] = value
                    part["P_rupees_per_lot"] = to_rupees_per_lot(
                        part["P"], part["level"], part["lot_size"]
                    )
                    rows.append(part)
        print(f"{variant} / {kind}: hedged {len(windows.table)} windows, {len(METHODS)} methods")
    return pd.concat(rows, ignore_index=True), windows


def per_seed(frame: pd.DataFrame, column: str = "P") -> list[np.ndarray]:
    """Per-window values as one array per seed, windows in order."""
    return [g.sort_values("window")[column].to_numpy() for _, g in frame.groupby("seed", sort=True)]


def metrics(frame: pd.DataFrame, lam: float, mask: np.ndarray | None = None) -> dict:
    """Seed-averaged summary (and spread over seeds) of one method's windows."""
    out = []
    for _, g in frame.groupby("seed"):
        g = g.sort_values("window")
        if mask is not None:
            g = g[mask]
        s = summarize(g["P"].to_numpy(), g["cost"].to_numpy(), lam)
        ok = g["P"].notna()
        s["mean_rupees"] = float(g.loc[ok, "P_rupees_per_lot"].mean())
        s["std_rupees"] = float(g.loc[ok, "P_rupees_per_lot"].std(ddof=1))
        s["cost_rupees"] = float(
            to_rupees_per_lot(g.loc[ok, "cost"], g.loc[ok, "level"], g.loc[ok, "lot_size"]).mean()
        )
        out.append(s)
    avg = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
    avg["entropic_seed_sd"] = (
        float(np.std([o["entropic"] for o in out], ddof=1)) if len(out) > 1 else 0.0
    )
    avg["seeds"] = len(out)
    return avg


def report(
    results: pd.DataFrame, windows, cfg: dict, args, out: Path, variant: str
) -> pd.DataFrame:
    step = VARIANTS[variant].get("step")
    # overlapping windows: resample runs of as many windows as one window overlaps
    block = -(-cfg["market"]["maturity_days"] // step) if step else 1
    out.mkdir(parents=True, exist_ok=True)
    lam = cfg["risk"]["lam"]
    results.to_csv(out / "per_window.csv", index=False)
    masks = groups(windows.table, cfg["periods"])

    summary, comparisons, breakdowns = [], [], []
    for (kind, source), part in results.groupby(["option", "hedge_price"], sort=False):
        by_method = {m: part[part.method == m] for m in METHODS}
        for m in METHODS:
            summary.append(
                {"option": kind, "hedge_price": source, "method": m} | metrics(by_method[m], lam)
            )
        for m in METHODS[1:]:
            d = bootstrap_difference(
                per_seed(by_method["band"]),
                per_seed(by_method[m]),
                lam,
                args.bootstrap,
                block=block,
            )
            comparisons.append({"option": kind, "hedge_price": source, "versus": m} | d)
        for name, mask in masks.items():
            if not mask.any():
                continue
            for m in METHODS:
                breakdowns.append(
                    {"option": kind, "hedge_price": source, "group": name, "method": m}
                    | metrics(by_method[m], lam, mask)
                )
    summary, comparisons = pd.DataFrame(summary), pd.DataFrame(comparisons)
    breakdowns = pd.DataFrame(breakdowns)
    summary.to_csv(out / "summary.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    breakdowns.to_csv(out / "breakdowns.csv", index=False)
    for kind in results.option.unique():
        figure(results[results.option == kind], kind, out / f"fig_backtest_{kind}.png")
    write_markdown(summary, comparisons, breakdowns, windows, cfg, out / "backtest.md", variant)
    print(f"wrote {out / 'backtest.md'} and the tables and figures next to it")
    return comparisons.assign(variant=variant)


def figure(results: pd.DataFrame, kind: str, path: Path) -> None:
    """Left: final wealth per window in rupees per lot (spot). Right: mean cost per lot."""
    spot = results[results.hedge_price == "spot"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    data = [spot[spot.method == m]["P_rupees_per_lot"].dropna() / 1000 for m in METHODS]
    sideways = (
        {"orientation": "horizontal"}
        if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
        else {"vert": False}
    )
    box = a.boxplot(data, patch_artist=True, widths=0.55, showfliers=True, **sideways)
    for patch, m in zip(box["boxes"], METHODS, strict=True):
        patch.set(facecolor=COLOUR[m], alpha=0.75, edgecolor="white")
    for median in box["medians"]:
        median.set(color="black", linewidth=1.2)
    a.set_yticks(range(1, len(METHODS) + 1), [LABEL[m] for m in METHODS])
    a.invert_yaxis()
    a.axvline(0, color="#999999", linewidth=0.8)
    a.set(xlabel="Final wealth P per window, thousand rupees per lot (spot hedge)")
    a.set_title(f"{kind.capitalize()} call: outcome of each real month", loc="left")
    costs = [
        results[(results.method == m) & (results.hedge_price == src)]
        .assign(r=lambda g: to_rupees_per_lot(g["cost"], g["level"], g["lot_size"]))["r"]
        .mean()
        for m in METHODS[:-1]
        for src in ["spot", "futures"]
    ]
    y = np.arange(len(METHODS) - 1)
    b.barh(y - 0.2, costs[0::2], height=0.38, color=[COLOUR[m] for m in METHODS[:-1]], label="spot")
    b.barh(
        y + 0.2,
        costs[1::2],
        height=0.38,
        color=[COLOUR[m] for m in METHODS[:-1]],
        alpha=0.45,
        label="futures (lighter)",
    )
    b.set_yticks(y, [LABEL[m] for m in METHODS[:-1]])
    b.invert_yaxis()
    b.set(xlabel="Mean transaction cost per window, rupees per lot")
    b.set_title("What hedging costs", loc="left")
    b.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=2, fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt(x: float, scale: float = 1.0, digits: int = 5) -> str:
    return "n/a" if pd.isna(x) else f"{x * scale:.{digits}f}"


def write_markdown(summary, comparisons, breakdowns, windows, cfg, path: Path, variant) -> None:
    t = windows.table
    lines = [
        f"# NIFTY backtest (Phase 10): {variant}",
        "",
        f"Variant: {VARIANT_TEXT[variant]}.",
        "",
        "Generated by `scripts/backtest_nifty.py`. Every hedger is run on each non-overlapping",
        f"21-trading-day window of real NIFTY closes: **{len(t)} windows**, {t.start.min()} to",
        f"{t.end.max()}. Networks: seeds {sorted(set(cfg['seeds']))}, one per tax period's cost.",
        "Final wealth P = -payoff + hedge gains - costs (Eq. 4), in normalised units (start = 1)",
        "and in rupees per lot. Risk = rho(P) = log mean exp(-P) over windows (lambda = 1, the",
        "paper's price measure); lower is better. Mean P is negative because the dealer pays the",
        "option and receives no premium here; what matters is the comparison between hedgers.",
        "",
    ]
    for (kind, source), s in summary.groupby(["option", "hedge_price"], sort=False):
        lines += [
            f"## {kind.capitalize()} call, hedged at the {source} price",
            "",
            "| Hedger | Windows | Risk rho(P) | Mean P | Std P | Worst-5% loss | Mean cost "
            "| Mean P, Rs/lot | Std P, Rs/lot | Cost, Rs/lot |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in s.iterrows():
            seeds = f" (sd {r.entropic_seed_sd:.5f})" if r.method in NETWORKS else ""
            lines.append(
                f"| {LABEL[r.method]} | {r.windows:.0f} | {fmt(r.entropic)}{seeds} "
                f"| {fmt(r['mean'])} | {fmt(r['std'])} | {fmt(r.es95)} "
                f"| {fmt(r.mean_cost, digits=6)} "
                f"| {r.mean_rupees:,.0f} | {r.std_rupees:,.0f} | {r.cost_rupees:,.0f} |"
            )
        c = comparisons[(comparisons.option == kind) & (comparisons.hedge_price == source)]
        lines += [
            "",
            "Band network minus each other hedger, risk rho(P) (negative: the band network is less",
            "risky). 95% paired bootstrap interval over windows; it excludes 0 when the gap is",
            "unlikely to be luck of the sample.",
            "",
            "| Versus | Difference | 95% interval | Clear? |",
            "| --- | --- | --- | --- |",
        ]
        for _, r in c.iterrows():
            verdict = "band better" if r.high < 0 else ("band worse" if r.low > 0 else "not clear")
            lines.append(
                f"| {LABEL[r.versus]} | {fmt(r.difference, digits=6)} "
                f"| [{fmt(r.low, digits=6)}, {fmt(r.high, digits=6)}] | {verdict} |"
            )
        lines.append("")
    lines += [
        "## Breakdowns (spot hedge, risk rho(P) by group of windows)",
        "",
    ]
    for kind, b in breakdowns[breakdowns.hedge_price == "spot"].groupby("option", sort=False):
        lines += [
            f"### {kind.capitalize()} call",
            "",
            "| Group | Windows | " + " | ".join(LABEL[m] for m in METHODS) + " |",
            "| --- | --- | " + " | ".join("---" for _ in METHODS) + " |",
        ]
        for name, g in b.groupby("group", sort=False):
            g = g.set_index("method")
            lines.append(
                f"| {name} | {g.loc['band', 'windows']:.0f} | "
                + " | ".join(fmt(g.loc[m, "entropic"]) for m in METHODS)
                + " |"
            )
        lines.append("")
    n_fut = int(summary[summary.hedge_price == "futures"]["windows"].min())
    lines += [
        "## How to read this",
        "",
        "- Each window is one real month, so each figure rests on a few hundred outcomes at",
        "  most: read the intervals, not just the point estimates. Breakdown groups are smaller.",
        f"- Futures hedge: {n_fut} of {len(t)} windows have every futures close needed (a window",
        "  is left out if NSE's archive misses a day); comparisons use the same windows.",
        "- sigma for the delta and Whalley-Wilmott hedges and for the networks' input is realised",
        "  volatility over the 63 trading days before each window (Phase 9), nothing later.",
        "- The costs c are those of the window's start date, plus half the bid-ask spread ("
        + ("0.5 index points" if variant == "stress_spread" else "half a tick")
        + ");",
        "  brokerage is not included (docs/09-calibration.md).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_robustness(comparisons: pd.DataFrame, path: Path) -> None:
    """The band network's paired comparisons in every variant, side by side."""
    lines = [
        "# Backtest robustness: does the answer survive the assumptions?",
        "",
        "Band network minus each other hedger, risk rho(P), 95% interval. Negative: the band",
        "network is less risky. Each row is one variant (docs/10-backtest.md).",
        "",
    ]
    for (kind, source), part in comparisons.groupby(["option", "hedge_price"], sort=False):
        lines += [
            f"## {kind.capitalize()} call, {source} hedge",
            "",
            "| Variant | Windows | " + " | ".join(f"vs {LABEL[m]}" for m in METHODS[1:]) + " |",
            "| --- | --- | " + " | ".join("---" for _ in METHODS[1:]) + " |",
        ]
        for variant, g in part.groupby("variant", sort=False):
            g = g.set_index("versus")
            cells = [
                f"{g.loc[m, 'difference']:+.5f} [{g.loc[m, 'low']:+.5f}, {g.loc[m, 'high']:+.5f}]"
                for m in METHODS[1:]
            ]
            lines.append(f"| {variant} | {int(g['windows'].min())} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/nifty_backtest.yaml")
    p.add_argument("--models", default="results/nifty_backtest/models")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="results/backtest")
    p.add_argument("--options", default="european,lookback", type=lambda s: s.split(","))
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        type=lambda s: s.split(","),
        help="comma list of " + ", ".join(VARIANTS),
    )
    args = p.parse_args()
    cfg, daily, book = load_inputs(args)
    root = Path(args.out)
    all_comparisons = []
    for variant in args.variants:
        out = root if variant == "main" else root / variant
        out.mkdir(parents=True, exist_ok=True)
        results, windows = run(args, cfg, daily, book, variant)
        all_comparisons.append(report(results, windows, cfg, args, out, variant))
    write_robustness(pd.concat(all_comparisons, ignore_index=True), root / "robustness.md")
    print(f"wrote {root / 'robustness.md'}")


if __name__ == "__main__":
    main()
