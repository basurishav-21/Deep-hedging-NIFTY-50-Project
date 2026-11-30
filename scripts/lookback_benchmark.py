"""Phase 8 (open item): the lookback's Whalley-Wilmott benchmark with both kinds of greeks.

    python scripts/lookback_benchmark.py                       # all 22 costs, 5 seeds (~20 min CPU)
    python scripts/lookback_benchmark.py --seeds 0 --cost-indices 0,11,21   # quick look

The paper says its lookback benchmark uses "numerically computed" Black-Scholes delta and
gamma, without saying for which monitoring. We use the continuous-monitoring formula
(as pfhedge does) in the main replication. The option actually pays the maximum of the
*daily* prices, which the continuous formula overvalues by 13-17% (docs/04-pricing.md).
This script runs Whalley-Wilmott both ways, with the same seeds and paths as the sweep:

* continuous: the formula, as in the main sweep (its numbers must equal the sweep's);
* daily: the Broadie-Glasserman-Kou correction for daily checks
  (ndh.greeks.lookback_call_price_daily).

and sets both beside the paper's Table B4 Whalley-Wilmott column. Writes
results/lookback_benchmark/lookback_ww_monitoring.{csv,md}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ndh.config import cost_grid, load_config
from ndh.hedgers import WhalleyWilmottHedger
from ndh.market import make_time_grid
from ndh.options import OptionSpec
from ndh.paper_values import table_b4_price
from ndh.train import MarketSetup, evaluate
from ndh.utils import set_seed


def run(cfg: dict, cost_indices: list[int], seeds: list[int], device: str) -> pd.DataFrame:
    m, t = cfg["market"], cfg["training"]
    grid = make_time_grid(m["maturity_days"], m["days_per_year"], m["time_grid"])
    costs = cost_grid(cfg)
    rows = []
    for monitoring in ["continuous", "daily"]:
        option = OptionSpec("lookback", 1.03, monitoring)
        for ci in cost_indices:
            for seed in seeds:
                set_seed(seed)  # same seeding as ndh.experiment.run_one
                generator = torch.Generator(device=device).manual_seed(seed)
                setup = MarketSetup(
                    option, grid, m["sigma"], costs[ci], cfg["risk"]["lam"], m["scheme"], device
                )
                hedger = WhalleyWilmottHedger(option, costs[ci], cfg["risk"]["lam"])
                e = evaluate(hedger, setup, t["n_paths"], t["n_eval"], generator)
                rows.append(
                    {"monitoring": monitoring, "cost_index": ci, "cost": costs[ci], "seed": seed}
                    | e.as_dict()
                )
            price = np.mean([r["price"] for r in rows[-len(seeds) :]])
            print(f"{monitoring} c{ci:02d}: price {price:.6f}")
    return pd.DataFrame(rows)


def write_report(results: pd.DataFrame, out: Path) -> None:
    results.to_csv(out / "lookback_ww_monitoring.csv", index=False)
    mean = results.groupby(["monitoring", "cost_index", "cost"]).price.agg(["mean", "std"])
    mean = mean.reset_index()
    paper = table_b4_price()
    lines = [
        "# Lookback: Whalley-Wilmott with continuous vs daily-monitoring greeks",
        "",
        "Price = entropic risk of the hedged position (lower is better), mean over seeds.",
        "Paper = Table B4, Whalley-Wilmott column. Units: 1e-6 for the differences.",
        "",
        "| c | Paper | Ours, continuous | Ours, daily (BGK) | continuous - paper | daily - paper |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for ci in sorted(mean.cost_index.unique()):
        cont = mean[(mean.monitoring == "continuous") & (mean.cost_index == ci)].iloc[0]
        daily = mean[(mean.monitoring == "daily") & (mean.cost_index == ci)].iloc[0]
        match = paper[np.isclose(paper.cost, cont.cost, rtol=0, atol=6e-7)]
        p = match.whalley_wilmott.iloc[0] if len(match) else float("nan")
        lines.append(
            f"| {cont.cost:.2e} | {p:.6f} | {cont['mean']:.6f} | {daily['mean']:.6f} "
            f"| {1e6 * (cont['mean'] - p):+.0f} | {1e6 * (daily['mean'] - p):+.0f} |"
        )
    lines += [
        "",
        "Read: if the paper's benchmark used continuous greeks, the continuous column should",
        "match it; if it used daily ones, the daily column should. Which one is closer, and by",
        "how much at high costs, is discussed in docs/08-replication.md.",
        "",
    ]
    (out / "lookback_ww_monitoring.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/paper_authors_grid.yaml")
    p.add_argument("--out", default="results/lookback_benchmark")
    p.add_argument("--cost-indices", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    cfg = load_config(args.config)
    indices = args.cost_indices or list(range(len(cost_grid(cfg))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = run(cfg, indices, args.seeds or cfg["seeds"], args.device)
    write_report(results, out)
    print(f"wrote {out / 'lookback_ww_monitoring.md'}")


if __name__ == "__main__":
    main()
