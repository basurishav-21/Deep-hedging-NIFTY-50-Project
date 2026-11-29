"""Train and evaluate ONE hedger at ONE cost, then print and save the result.

Examples (from the project folder, with the virtual environment active):

    python scripts/train_one.py --config configs/dev.yaml --cost 0.001
    python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method band
    python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method whalley_wilmott
    python scripts/train_one.py --config configs/base.yaml --cost 0.00055 --option lookback

Uses exactly the same code as the full sweeps (ndh.experiment.run_one).
Results are written to runs/ (ignored by Git).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ndh.config import load_config
from ndh.experiment import METHODS, run_one
from ndh.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/dev.yaml")
    parser.add_argument("--method", default="feedforward", choices=METHODS)
    parser.add_argument("--option", choices=["european", "lookback"], help="override the config")
    parser.add_argument("--cost", type=float, required=True, help="transaction cost rate c")
    parser.add_argument("--seed", type=int, help="default: the config's first seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    option = args.option or cfg["option"]["kind"]
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    device = get_device(cfg["device"])
    res = run_one(cfg, option, args.method, args.cost, seed, device, progress=True)
    row = res.row

    minutes = row["seconds"] / 60
    print(f"\n{args.method} | {option} | c = {args.cost:g} | seed {seed} | {minutes:.1f} min")
    if res.history:
        print(f"first / last training loss: {res.history[0]:.6f} / {res.history[-1]:.6f}")
    print(f"evaluation loss  : {row['loss']:.6f} +- {row['loss_std']:.6f}")
    print(f"utility (paper)  : {row['utility']:.6f}")
    print(f"evaluation price : {row['price']:.6f} +- {row['price_std']:.6f}")

    out = Path("runs") / cfg["experiment"]["name"]
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.method}_{option}_c{args.cost:g}_s{seed}.json"
    record = {"args": vars(args), "config": cfg, "history": res.history, **row}
    (out / name).write_text(json.dumps(record, indent=1, default=str))
    print(f"saved {out / name}")


if __name__ == "__main__":
    main()
