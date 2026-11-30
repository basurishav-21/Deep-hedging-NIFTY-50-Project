# Reproducing every result

Every number in this repository can be regenerated with the commands below, in this order. Steps
1-4 run on any laptop. Step 5 needs a GPU, and the free one on Kaggle is enough. Steps 6-7 run on
the laptop again.

| Step | Time | Produces |
| --- | --- | --- |
| 1. Install and test | 10 min | a working environment, every formula checked |
| 2. Download data | 1-2 h (resumable) | `data/raw/` (not committed) |
| 3. Build the data | 1 min | `data/processed/`, `results/data/` |
| 4. Calibrate | 1 min | `results/calibration/`, `configs/nifty_*.yaml` |
| 5. Kaggle sessions | about 6 h + 3.5 h (+ 6 h optional) | `results/replication_*`, `results/nifty_*`, `results/lookback_benchmark/` |
| 6. Backtest | 1-2 min | `results/backtest/` |
| 7. Report | seconds | the results sections of README.md and docs/ |

## 1. Install and test

Python 3.10 or newer. Install PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/);
the CPU build is enough on a laptop), then the package:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,data]"
pytest
```

All tests should pass. `pre-commit install` adds the same style checks the CI runs.

## 2. Download the data

```bash
python scripts/download_data.py
```

It fetches NSE's daily index closes and futures-and-options files (old format until 5 July 2024,
the newer UDiFF format after), plus NIFTY 50 and India VIX from Yahoo Finance. It can be stopped
and rerun at any time: files already saved are skipped. Holidays show up as "missing", which is
expected. The summary at the end should show no errors.

## 3. Build the data

```bash
python scripts/build_data.py
```

This builds one clean daily table, the futures table and the one-month windows. It also writes
`results/data/data_report.md`, which checks the sources against each other, the old file format
against the new, lot sizes against `configs/market_rules.yaml`, and lists every daily move above
5%.

## 4. Calibrate

```bash
python scripts/calibrate_nifty.py
```

This measures σ and the cost rate c for each tax period, and writes `configs/nifty_sim.yaml` and
`configs/nifty_backtest.yaml`. Commit and push them: the Kaggle runs read them from GitHub.

## 5. Kaggle sessions (GPU)

1. On kaggle.com: **Create → New Notebook → File → Import Notebook** →
   `notebooks/kaggle_runner.ipynb`.
2. Right-hand panel: **Accelerator: GPU T4 x2**, **Internet: On**. (Not the P100: Kaggle's
   current PyTorch build no longer supports it.)
3. **Add-ons → Secrets**: add `GITHUB_TOKEN`, a fine-grained GitHub token with read-only access to
   this repository, and tick it for the notebook. (Or upload the repository as a private Kaggle
   dataset named `nifty-deep-hedging`.)
4. In **cell 3** set `SESSION`, then **Save Version → Save & Run All (Commit)**:

   | SESSION | Runs | Time on two T4s |
   | --- | --- | --- |
   | `"replication"` | The paper's 660-job grid on the authors' 28-step grid, Appendix A, figures | about 6 h |
   | `"nifty"` | The NIFTY-calibrated simulation, the backtest networks (base and stress costs), the lookback benchmark | about 3.5 h |
   | `"driftfree"` | The paper's grid without the notebook's drift (optional comparison) | about 6 h |

5. When a version finishes, open its **Output** tab, download `results.zip` and unzip it into the
   project folder. It contains a `results/` folder, and its contents merge into yours.

Each session stops starting jobs before Kaggle's 12-hour limit, so its `results.zip` is always
written. Kaggle's free tier gives about 30 GPU hours a week.

## 6. Backtest

After the `"nifty"` session's results are unzipped:

```bash
python scripts/backtest_nifty.py
```

This runs every hedger on every real month, hedged at spot and in futures, in four variants (main,
stress spread, VIX σ, overlapping months). The output goes to `results/backtest/`.

## 7. Report

```bash
python scripts/make_report.py
```

This fills every results section from the files above. It can run at any point, and marks
anything not yet produced as pending. Then commit and push:

```bash
git add .
git commit -m "Results"
git push
```

## Smaller, faster runs

Every script takes a config. `configs/dev.yaml` runs a tiny version of the experiment in seconds
on a laptop. `scripts/run_sweep.py` has `--options`, `--methods`, `--cost-indices`, `--seeds` and
`--shard` to run any part of the grid.
