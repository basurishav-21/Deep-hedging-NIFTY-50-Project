"""Phase 8: run the paper's experiment grid (Section 5), resumably, on CPU or GPU.

Every combination of option x method x cost x seed is trained (1,000 iterations of 50,000
paths) and evaluated (20 batches). Results are appended to <out>/results.csv one row at a
time, so the sweep can stop and restart (on Kaggle: across sessions) without redoing work.

    python scripts/run_sweep.py --config configs/paper_authors_grid.yaml \
        --out results/replication_authors_grid
    python scripts/run_sweep.py --config configs/dev.yaml --out runs/sweep_dev   # quick trial
    python scripts/run_sweep.py ... --shard 1/2      # this machine runs half of the grid
    python scripts/run_sweep.py ... --deadline 1796020000   # stop starting jobs before then

On Kaggle the notebook runs two shards at once, one per T4 GPU (--device cuda:0 / cuda:1,
separate --out folders), then joins them with scripts/merge_shards.py.

Also writes <out>/histories.jsonl (training loss per iteration, for Figs 4 and 6) and
<out>/models/*.pt (trained weights, for the band plots of Fig 3).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import torch

from ndh.config import cost_grid, load_config
from ndh.experiment import METHODS, run_one
from ndh.utils import get_device


def done_keys(results: Path) -> set[tuple]:
    if not results.exists():
        return set()
    with results.open() as f:
        return {
            (r["option"], r["method"], int(r["cost_index"]), int(r["seed"]), float(r["lr"]))
            for r in csv.DictReader(f)
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--options", default="european,lookback")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--seeds", help="comma list; default: the config's seeds")
    p.add_argument("--cost-indices", help="comma list of positions in the 22-cost grid")
    p.add_argument("--lr", type=float, help="override the learning rate (Appendix A)")
    p.add_argument("--shard", default="1/1", help="k/n: run every n-th job starting at k")
    p.add_argument("--device", help="override the config's device, e.g. cuda:1")
    p.add_argument(
        "--deadline",
        type=float,
        help="Unix time; no job is started unless it can finish before then (Kaggle's limit)",
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device or cfg["device"])
    lr = args.lr if args.lr is not None else cfg["training"]["lr"]
    costs = cost_grid(cfg)
    cost_idx = (
        [int(i) for i in args.cost_indices.split(",")] if args.cost_indices else range(len(costs))
    )
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    k, n = (int(x) for x in args.shard.split("/"))

    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    results = out / "results.csv"
    done = done_keys(results)
    jobs = list(
        itertools.product(args.options.split(","), args.methods.split(","), cost_idx, seeds)
    )
    jobs = [j for i, j in enumerate(jobs) if i % n == k - 1]
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3], lr) not in done]
    print(f"device {device} | {len(jobs)} jobs in this shard, {len(jobs) - len(todo)} already done")
    (out / "config_used.json").write_text(json.dumps({**cfg, "lr_used": lr}, indent=1, default=str))

    longest = 0.0  # slowest job so far, to judge whether the next one fits before the deadline
    for i, (option, method, ci, seed) in enumerate(todo, 1):
        if args.deadline and time.time() + 1.5 * longest > args.deadline:
            print(f"deadline: stopping with {len(todo) - i + 1} jobs left (rerun to resume)")
            break
        start = time.time()
        res = run_one(cfg, option, method, costs[ci], seed, device, lr)
        longest = max(longest, time.time() - start)
        row = {"cost_index": ci, **res.row}
        new_file = not results.exists()
        with results.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        tag = f"{method}_{option}_c{ci:02d}_s{seed}_lr{lr:g}"
        if res.history:
            with (out / "histories.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "tag": tag,
                            **{k: row[k] for k in ("option", "method", "cost", "seed", "lr")},
                            "loss": res.history,
                        }
                    )
                    + "\n"
                )
            torch.save(res.hedger.state_dict(), out / "models" / f"{tag}.pt")
        print(
            f"[{i}/{len(todo)}] {tag}: loss {row['loss']:.6f}  price {row['price']:.6f}  "
            f"({row['seconds']:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
