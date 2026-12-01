# NIFTY 50 Deep Hedging: No-Transaction Band Network

[![CI](https://github.com/basurishav-21/Deep-hedging-NIFTY-50-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/basurishav-21/Deep-hedging-NIFTY-50-Project/actions/workflows/ci.yml)
[![Dashboard](https://github.com/basurishav-21/Deep-hedging-NIFTY-50-Project/actions/workflows/pages.yml/badge.svg)](https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-orange)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

A from-scratch reproduction of **Imaki, Imajo, Ito, Minami and Nakagawa (2021), _No-Transaction
Band Network: A Neural Network Architecture for Efficient Deep Hedging_
([arXiv:2103.01775](https://arxiv.org/abs/2103.01775))**, followed by the same method calibrated
to, and backtested on, the **NIFTY 50** index from 2010 to 2026.

The method is not changed. Every formula is its own tested function, in the paper's order, citing
its equation number. Where the paper leaves a detail out, the choice is written down in
[`docs/`](docs/) as an explicit assumption. Every claim is judged by a rule fixed before the
results were seen.

**[Open the interactive research dashboard →](https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/)** the whole study on one page, with the
trained networks running live in your browser.

[![The research dashboard: the band the network learned, around the Black–Scholes delta](docs/assets/dashboard_hero.png)](https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/)

## At a glance

- **The paper's central claims reproduce.** The band network has the lower loss at 21 of 22 costs
  for both options, learns on its own to stop trading when costs are high, and trains in 56–105
  iterations where the standard feed-forward network needs 616 or does not settle within 1,000.
- **The paper's exact table values do not,** within the strict rule used here (27 of 66 cells
  within two standard errors). Matching them digit by digit turned up four details the paper
  does not state ([below](#what-we-found-about-the-paper)).
- **On NIFTY 50,** the advantage holds in simulation at India's volatility. On 195 real months it
  trades less (₹58 per lot a month in costs, against ₹85 for the feed-forward network and ₹151 for
  daily delta hedging, European call) but is not clearly less risky than the other trained
  hedgers: at India's low costs, there is little left to save.
- **Engineering:** 207 Python tests and 23 browser-against-PyTorch parity tests run on every push;
  660 training and scoring runs on Kaggle's free GPUs; every results section is generated from the
  result files by one script.

## Results

<!-- REPORT:HEADLINE:START -->
- **Replication (paper §5):** the band network's loss is at most the feed-forward network's at 21/22 costs (European; verdict: holds); 27/66 cells of Table B2 reproduced within 2 standard errors (not reproduced within error). Details: [docs/08](docs/08-replication.md#5-results).
- **NIFTY-calibrated simulation:** band network's loss at most the feed-forward's at 22/22 costs (holds). Details: [docs/09](docs/09-calibration.md).
- **Backtest on 195 real NIFTY months (European, spot hedge):** vs Feed-forward network: no clear difference; vs Whalley-Wilmott: no clear difference; vs Black-Scholes delta: no clear difference; vs No hedge: band network clearly less risky. Details: [docs/10](docs/10-backtest.md).

![Replication, European (paper Fig. 2)](results/replication_authors_grid/fig2_european.png)

![Backtest, European](results/backtest/fig_backtest_european.png)
<!-- REPORT:HEADLINE:END -->

This block, and every results section in `docs/`, is written by
[`scripts/make_report.py`](scripts/make_report.py) from the result files, using rules fixed
before the results were seen (next section).

## How the results are judged

Each claim has a rule written down before any full-size run. The report script applies it
mechanically.

| Claim | Rule | What each outcome means |
| --- | --- | --- |
| The band network hedges better than the feed-forward network (paper Fig. 2) | Band loss ≤ feed-forward at ≥ 90% of the 22 costs, never worse by more than 2 standard errors | **Holds**: the paper's main result reproduces. **Holds partly**: same direction, weaker. **Does not hold**: our implementation or the paper's set-up differs; see docs/08 |
| Our numbers match the paper's tables | ≥ 80% of table cells within 2 standard errors (≥ 50%: "mostly") | Tests that the code reproduces the paper's set-up, not only its conclusions |
| The band network learns not to hedge at high costs (Fig. 3, Table B1) | Its price stops changing (within 2×10⁻⁵) beyond some cost | Shows it finds the "do nothing" strategy on its own |
| It trains faster (Fig. 4) | Fewer iterations for its 20-iteration average loss to come within 10⁻⁴ of the better network's final loss | The paper's efficiency claim |
| Price spread grows like c^(2/3) (§5.1) | Fitted exponent within 2/3 ± 0.15 for small costs | Agreement with the Whalley–Wilmott theory |
| On real NIFTY months, the band network is less risky than each benchmark | 95% paired bootstrap interval of the risk difference | **Below zero**: clearly less risky. **Contains zero**: no clear difference over nearly 17 years of data. **Above zero**: clearly more risky |

## What we found about the paper

Replicating it closely turned up four things the paper doesn't state
([docs/08, section 6](docs/08-replication.md#6-four-things-the-paper-doesnt-say-found-while-replicating)):

1. **Its tables use 28 hedging steps, not 30.** The authors' code computes the number of steps as
   `int((30/365)/(1/365))`, which floating point rounds to 29 time points. Their zero-cost price
   0.022101 equals the Black–Scholes price for 28 days; we reproduce it (0.022100).
2. **The public notebook adds a slight downward drift that the tables don't seem to have.** The
   paper's no-hedge level (0.022675) matches the drift-free value (0.022665), not the notebook's
   (0.022608). A drift-free rerun of the whole grid confirms it: 45 of the 66 Table B2 prices
   fall within 2 standard errors of the paper's, against 27 with the drift.
3. **Its Whalley–Wilmott benchmark uses a band about 13% narrower than its own Eq. 20.** With that
   band, our numbers match the paper's within one standard deviation at three of the four costs
   tested and just outside at the highest (−35 against 33, in 10⁻⁶); with Eq. 20 as printed, they
   don't. Our code keeps Eq. 20. The paper's main comparison, band network against feed-forward
   network, is unaffected.
4. **Its lookback benchmark's greeks assume the price is watched continuously.** The lookback pays
   the highest *daily* price, and the continuous-monitoring formula overvalues that by 13–17%.
   Correcting the greeks for daily monitoring does not explain Table B4 either: with both versions
   our Whalley–Wilmott stops trading at high costs and levels off at 0.018347, while the paper's
   keeps rising to 0.020775. The continuous version is slightly closer (docs/08, section 6.3).

## The idea in two minutes

A dealer sells an option and hedges by trading the underlying index. Every trade costs a little:
taxes, fees, and half the bid–ask spread. Hedging perfectly would mean trading every day, so the
dealer must balance risk against cost.

*Deep hedging* trains a neural network to choose the hedge, scoring it with a risk measure (here
the entropic risk, paper Eq. 3) of the dealer's final profit after costs. A plain network has to
learn, through its inputs, how much it already holds. That makes training slow.

The paper's **no-transaction band network** outputs a *band* instead: a lower and an upper
holding. If the current position is inside the band, the dealer does nothing; if it is outside,
the dealer trades to the nearest edge. Theory says the optimal strategy has exactly this shape,
so the network only has to learn where the edges are. It learns faster and hedges better.

## Building on it: NIFTY 50

| Step | What | Where |
| --- | --- | --- |
| Data | NSE daily closes, India VIX and every NIFTY futures contract, 4 Jan 2010 to 27 Nov 2026 (4,173 trading days), cross-checked against Yahoo Finance | [docs/01](docs/01-data.md) |
| Calibration | σ from 63-day realised volatility (median 0.14, against the paper's 0.20); c from the taxes and fees of each tax period plus half the bid–ask spread | [docs/09](docs/09-calibration.md) |
| Simulation | The paper's experiment rerun at NIFTY's volatility, over 21-trading-day months | [docs/09](docs/09-calibration.md) |
| Backtest | Every hedger run on 195 real one-month windows, hedged at the index close and, as a check, in futures with contract rolls; results in normalised units and rupees per lot, with four robustness variants | [docs/10](docs/10-backtest.md) |

The bid–ask spread is not published historically. Two estimators from daily prices were tried
and fail on a market this liquid (`results/calibration/spread_evidence.md`). So the spread is set
from the exchange's tick size (base case: half a tick per trade) with a stress case of 0.5 index
points, and every NIFTY result is run with both.

## The interactive dashboard

**[https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/](https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/)**

A single page in eleven chapters: the problem, the idea, the theory with every equation, the
replication against the paper's tables, the four findings, NIFTY data and calibration, the NIFTY
results, and the engineering behind it. Every number on it is exported from the result files by
[`scripts/export_dashboard.py`](scripts/export_dashboard.py), and the verdicts come from the same
functions as this README.

Its **Hedging lab** runs the actual trained networks in your browser: pick a cost, simulate
thousands of paths, and compare the band network, the feed-forward network, Whalley–Wilmott,
delta hedging and no hedge. The browser maths mirrors `src/ndh` function by function and is
tested against PyTorch to 10⁻⁹ ([`dashboard/tests/`](dashboard/tests/)).

[![The Hedging lab: five hedgers on the same simulated paths](docs/assets/dashboard_lab.png)](https://basurishav-21.github.io/Deep-hedging-NIFTY-50-Project/#lab)

To build it locally (Node.js 20 or later):

```bash
python scripts/export_dashboard.py --fixtures   # data and test references from results/
cd dashboard && npm ci && npm test && npm run build
# open dashboard/dist/index.html in a browser: it works offline
```

GitHub Actions rebuilds and publishes it on every push to `main`
([`.github/workflows/pages.yml`](.github/workflows/pages.yml)).

## Reproducing the results

The full guide is [`docs/reproduce.md`](docs/reproduce.md). In short:

```bash
pip install -e ".[dev,data]"          # after installing PyTorch
pytest                                # every formula's test
python scripts/download_data.py       # NSE and Yahoo files (resumable, about 1-2 hours)
python scripts/build_data.py          # clean daily table, futures, windows, data report
python scripts/calibrate_nifty.py     # sigma, costs, the NIFTY configs
# Kaggle (free GPU): notebooks/kaggle_runner.ipynb with SESSION = "replication", "nifty",
# and optionally "driftfree"
python scripts/backtest_nifty.py      # real-path backtest, all four variants
python scripts/make_report.py         # writes every results section
python scripts/export_dashboard.py    # refreshes the dashboard's data
```

The full experiment grid takes about 160 hours on a laptop CPU and about 9.5 hours on Kaggle's
free GPUs (two GPUs per session), so the long runs live in
[`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb).

## Engineering

- **Tests:** 207 Python tests (plus one that runs only on a GPU) cover every formula against
  closed forms, the paper's own numbers and the authors' library; 23 parity tests check the
  dashboard's browser maths against PyTorch. All run on every push
  ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), together with `ruff` lint and format
  checks; pre-commit hooks run the same checks locally.
- **Pre-registered verdicts:** the rules in the table above were written before any full-size run,
  and [`scripts/make_report.py`](scripts/make_report.py) applies them mechanically. A verdict is
  never edited by hand.
- **Reproducible runs:** fixed seeds, every configuration saved next to its results, and a Kaggle
  runner that splits the grid over two GPUs, stops before the session limit and resumes where it
  left off.
- **Data licensing respected:** raw exchange data is downloaded by script, never committed.

## Project layout

```text
configs/               experiment settings
  base.yaml              the paper's Section 5 set-up
  paper_authors_grid.yaml, paper_driftfree_grid.yaml    replication runs
  nifty_sim.yaml, nifty_backtest.yaml                   written by calibrate_nifty.py
  market_rules.yaml      NIFTY taxes, fees, lot sizes and expiry days, each with a source
src/ndh/               the package, one module per paper section
  market.py              §2.1  price simulation (Eq. 1), costs (Eq. 2), payoffs
  risk.py                §2.2  utility, optimized certainty equivalent, entropic risk (Eq. 3)
  pnl.py, greeks.py      §2.3  final wealth (Eqs. 4-5), prices (Eqs. 6-7), Black-Scholes greeks
  hedgers/               §3-4  MLP (Eq. 8), feed-forward (Eq. 9), band network (Eqs. 12-13),
                               Whalley-Wilmott band (Eq. 20)
  train.py, experiment.py       training and evaluation (Eqs. 10-11, §5)
  data/, calibrate.py, spread.py    NIFTY data, calibration and spread evidence
  backtest.py, units.py  real-path backtest, rupees per lot
scripts/               command-line entry points (download, build, calibrate, sweep, figures,
                       backtest, report, dashboard export)
tests/                 automated checks, run on every push (GitHub Actions)
dashboard/             the research dashboard: src/ (page, charts, browser maths), tests/
                       (parity with PyTorch), site/data/ (exported results and network weights)
docs/                  a plain-language page per phase
notebooks/             the Kaggle runner
results/               tables, figures, trained models and reports (raw NSE data is not committed)
```

## Documentation

| Page | Covers |
| --- | --- |
| [00 Setup](docs/00-setup.md) | Environment, tests, speed, troubleshooting log |
| [01 Data](docs/01-data.md) | Sources, file formats, cleaning, checks |
| [02 Market](docs/02-market.md) | §2.1: prices, costs, payoffs, time grids |
| [03 Risk](docs/03-risk.md) | §2.2: utilities and risk measures |
| [04 Pricing](docs/04-pricing.md) | §2.3: final wealth, prices, greeks |
| [05 Deep hedging](docs/05-deep-hedging.md) | §3: networks and training |
| [06 Band network](docs/06-band-network.md) | §4.1: the no-transaction band network |
| [07 Theory and benchmark](docs/07-theory-and-benchmark.md) | §4.2: Whalley–Wilmott |
| [08 Replication](docs/08-replication.md) | §5: the experiments, results, findings |
| [09 Calibration](docs/09-calibration.md) | NIFTY volatility and costs, NIFTY simulation |
| [10 Backtest](docs/10-backtest.md) | Real NIFTY months, variants, results |
| [Reproduce](docs/reproduce.md) | Every command, in order |

## Assumptions and limitations

- **Normalised units.** Every hedge starts at price 1, as in the paper; rupees per lot are a
  reporting conversion (level × lot size).
- **Zero interest rate,** as in the paper. In the futures backtest this shows up as carry.
- **Brokerage is excluded:** it is a flat fee per order, outside the paper's proportional cost.
- **Bid–ask spread:** set from the tick size, with a stress case (see above).
- **One real path per month:** about 195 outcomes, so every backtest comparison carries a
  bootstrap interval, and small groups are descriptive only.
- **Exact table values:** even without the drift, 45 of 66 Table B2 prices lie within 2 standard
  errors of the paper's, short of the 80% rule set in advance; every conclusion holds in both runs.

## Data

Market data comes from the National Stock Exchange of India's public archives and from Yahoo
Finance. Raw files are **not** redistributed: `scripts/download_data.py` fetches them, and only
derived statistics (volatility, costs, data-quality checks) are committed under `results/`.

## How to cite

GitHub's **Cite this repository** button (from [`CITATION.cff`](CITATION.cff)) gives APA and
BibTeX entries for this work. Please also cite the original paper:

Imaki, S., Imajo, K., Ito, K., Minami, K. and Nakagawa, K. (2021). No-Transaction Band Network:
A Neural Network Architecture for Efficient Deep Hedging. arXiv:2103.01775.

The authors' library, [pfhedge](https://github.com/pfnet-research/pfhedge), is used only inside
the tests, as an independent check of our formulas.

## Licence

MIT, see [LICENSE](LICENSE).
