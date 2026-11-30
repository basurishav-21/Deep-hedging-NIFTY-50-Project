# Phase 0: Project setup

**What this phase does:** prepares the project so that every later step is reproducible,
tested and easy to share. There is no finance in this phase yet.

## The pieces, in plain words

| File | What it is | Why it matters |
| --- | --- | --- |
| `pyproject.toml` | The project's ID card: its name and the libraries it needs | One command (`pip install -e ".[dev]"`) installs everything |
| `.venv/` | A private copy of Python just for this project | Libraries installed here can't clash with other projects |
| `src/ndh/` | The code itself, as an installable package | Tests and scripts import it the same way everywhere |
| `configs/*.yaml` | Every number an experiment uses, in plain text | Change a setting without touching code; see exactly what a run used |
| `tests/` | Small programs that check the code gives the right answers | A wrong formula is caught the moment it is written |
| `.pre-commit-config.yaml` | Checks that run automatically on every commit | Keeps the code tidy and consistent |
| `.github/workflows/ci.yml` | The same tests, run by GitHub on every push | Anyone can see that the project passes its checks |

## Configs: one base, small overrides

`configs/base.yaml` holds the paper's Section 5 settings: σ = 20%, a 30-day option, daily steps,
λ = 1, a network of 4 hidden layers × 32 units, 50,000 paths per iteration, 1,000 iterations and
5 seeds. Another config names `base: base.yaml` and lists only what it changes. For example,
`configs/dev.yaml` keeps the paper's market and model but uses far fewer paths and iterations, so
a test run finishes in minutes on a laptop.

The setting `time_grid` has two values:

- `paper`: 30 daily steps, as the paper states;
- `authors`: 28 steps, which is what the authors' public code actually produces (a rounding effect
  in `int((30/365)/(1/365))`). We use it only when comparing our numbers with the paper's tables.

## Seeds: the same "random" numbers every time

Monte Carlo simulation uses random numbers. A **seed** is the starting point of the random number
generator: the same seed always gives the same sequence. `set_seed()` fixes it for Python, NumPy
and PyTorch, so anyone who re-runs an experiment gets our exact numbers. The paper reports five
runs with different seeds; we use seeds 0 to 4.

## Speed test (step 0.4)

`scripts/benchmark_speed.py` times one training iteration on your machine. The real networks are
built later, so it times a stand-in of the same size doing the same amount of work. It prints the
seconds per iteration and an estimate for the full paper sweep. That estimate decides what runs on
the laptop and what goes to Kaggle.

The two networks are timed separately because they are run differently. The feed-forward network
needs the previous hedge as an input (Eq. 9), so it must be called 30 times in a row. The band
network does not (Eq. 12), so all 30 steps go through the network in one batch, followed by a cheap
step-by-step clamp. One iteration costs about the same for both; the paper's speed claim is about
the band network needing far *fewer* iterations to converge (Fig. 4), which Phase 8 tests.

### Measured on the development laptop (29 Nov 2026)

AMD Ryzen 7 4700U, 8 CPU threads, PyTorch 2.15 (CPU), 50,000 paths:

| Network | Seconds per iteration |
| --- | --- |
| Feed-forward | 1.14 |
| Band network | 1.47 |

One 1,000-iteration run of both networks takes about 44 minutes, and the full paper sweep
(440 runs) about 160 hours. **Decision:** the laptop runs development and tests with
`configs/dev.yaml` (5,000 paths, 50 iterations, seconds per run); the full sweeps in Phases 8-10
run on a Kaggle GPU.

### Measured on Kaggle (30 Nov 2026)

GPU T4 (one of the two is used), PyTorch 2.11 + CUDA 13.0, 50,000 paths, 30 steps:

| Network | Seconds per iteration |
| --- | --- |
| Feed-forward | 0.072 |
| Band network | 0.063 |

One 1,000-iteration run of both networks takes about 2.3 minutes, so the full paper sweep
(440 trained runs) was estimated at about 8 hours, within one Kaggle session (12-hour limit), run with
*Save Version → Save & Run All*. In practice each job took 73-77 s (training plus the
20 evaluation batches), so the 660-job grid would need 11-12 hours on one GPU: too close to the
limit. The notebook therefore runs **two shards at once, one per T4 GPU** (`--shard 1/2 --device
cuda:0` and `--shard 2/2 --device cuda:1`), joins them with `scripts/merge_shards.py`, and
passes `--deadline` so no job starts that cannot finish before 11 h 15 min. The replication then
takes about 6 hours and the NIFTY runs about 3-4 hours, each in its own session (cell 3:
`SESSION = "replication"` or `"nifty"`): results do not carry over between Kaggle sessions.

## Troubleshooting log

Problems met while building the project, kept so that others (and future us) can recognise them.

| Date | Symptom | Cause | Fix |
| --- | --- | --- | --- |
| 30 Nov 2026 | GitHub Actions (CI) red on commit `a2c5e26` (Phases 1 and 8); tests pass on the laptop | `src/ndh/data/sources.py` imports `requests`, which was only in the `data` extra. The laptop had it installed; CI installs only `.[dev]`, so `tests/test_data.py` failed to import | Added `requests>=2.31` to the `dev` extra in `pyproject.toml` (commit `e188fb8`, CI green). Lesson: CI is a clean machine, so every library a test touches must be listed in `dev` |
| 30 Nov 2026 | `download_data.py` crashed on 14-May-2012 | NSE wrote some old F&O dates with 2-digit years (`14-May-12`) | `parse_nse_dates` tries several date formats; unreadable files are kept in `unparsed/` and listed in `errors.txt` instead of stopping the download |
| 30 Nov 2026 | Data report listed 30 Mar 2021 as a "Yahoo row on a day NSE did not trade" | NSE's archive has the index-close file for that day but not the F&O file; the calendar used F&O files only, so a real trading day was dropped | Calendar = days with an NSE F&O file **or** an NSE index file; Yahoo-only days are listed but not added (`docs/01-data.md`) |
| 30 Nov 2026 | First Kaggle replication run: 96 of 660 jobs after 2 hours | About 75 s per job (73-77 s) on one GPU: the full grid would need 11-12 hours, at Kaggle's 12-hour limit (and about 450 model files in the output folder) | Cancelled. Two shards in parallel on the two T4s, a `--deadline` guard, and everything zipped into one output file, `results.zip` |
| 30 Nov 2026 | docs/09 called the 0.5-point half spread "one tick on each side" | Wrong: a NIFTY futures tick is 0.05 points (0.10 from April 2025 above 15,000), so 0.5 points is 5-10 ticks | Spread re-examined: daily-data estimators fail on NIFTY, so base = half a tick, stress = 0.5 points, both run (docs/09) |
| 1 Dec 2026 | Commit of the replication results blocked by pre-commit: `histories.jsonl (8707 KB) exceeds 5000 KB` | The `check-added-large-files` hook was set to 5 MB; the training curves of 668 runs are 8.7 MB | The 5 MB limit stays for every other file; `results/*/histories.jsonl` files are exempted by name in `.pre-commit-config.yaml` (GitHub's own limit is 100 MB) |
