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
