"""Join the output folders of parallel sweep shards into one results folder.

    python scripts/merge_shards.py --into results/replication_authors_grid \
        results/replication_authors_grid/shard1 results/replication_authors_grid/shard2

results.csv rows are combined (one row per job: a job finished twice keeps its last row),
histories.jsonl lines likewise, and models/*.pt are copied. config_used.json is taken from
the first shard. Safe to rerun.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

KEY = ["option", "method", "cost_index", "seed", "lr"]


def merge(shards: list[Path], into: Path) -> int:
    """Merge ``shards`` into ``into``; returns the number of result rows."""
    into.mkdir(parents=True, exist_ok=True)
    (into / "models").mkdir(exist_ok=True)
    frames = [pd.read_csv(into / "results.csv")] if (into / "results.csv").exists() else []
    histories: dict[str, str] = {}
    if (into / "histories.jsonl").exists():
        for line in (into / "histories.jsonl").read_text().splitlines():
            histories[json.loads(line)["tag"]] = line
    for shard in shards:
        if (shard / "results.csv").exists():
            frames.append(pd.read_csv(shard / "results.csv"))
        if (shard / "histories.jsonl").exists():
            for line in (shard / "histories.jsonl").read_text().splitlines():
                histories[json.loads(line)["tag"]] = line
        for model in (shard / "models").glob("*.pt"):
            shutil.copy2(model, into / "models" / model.name)
        if (shard / "config_used.json").exists() and not (into / "config_used.json").exists():
            shutil.copy2(shard / "config_used.json", into / "config_used.json")
    if not frames:
        return 0
    results = pd.concat(frames, ignore_index=True).drop_duplicates(KEY, keep="last")
    results = results.sort_values(KEY).reset_index(drop=True)
    results.to_csv(into / "results.csv", index=False)
    if histories:
        (into / "histories.jsonl").write_text("\n".join(histories.values()) + "\n")
    return len(results)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--into", required=True)
    p.add_argument("shards", nargs="+")
    args = p.parse_args()
    n = merge([Path(s) for s in args.shards], Path(args.into))
    print(f"{n} result rows in {args.into}")


if __name__ == "__main__":
    main()
