# 09 · Calibrating the model to NIFTY 50 (Phase 9)

The paper simulates a market with σ = 0.2 and a grid of 22 trading costs c. To *build on* the paper
with NIFTY 50 we keep every formula unchanged and only replace those two numbers with values
measured from real NIFTY data. Nothing else changes: same networks, same loss, same training.

Run it after the data is built:

```bash
python scripts/build_data.py        # makes data/processed/*.csv and the 21-day windows
python scripts/calibrate_nifty.py   # writes the report and two configs (below)
```

Outputs:

| File | What it is |
| --- | --- |
| `results/calibration/calibration.md` | The σ and c tables, with every intermediate number |
| `results/calibration/windows_calibrated.csv` | Each backtest window with its own σ and c (base and stress) |
| `results/calibration/spread_evidence.md`, `monthly_spreads.csv` | The daily-data spread estimators, and why the spread comes from the tick size instead |
| `configs/nifty_sim.yaml` | Simulation experiment: the paper's set-up with NIFTY's σ and time grid |
| `configs/nifty_backtest.yaml` | Networks for the real-path backtest (Phase 10) |

## 9.1 Time grid

NIFTY trades about 252 days a year, so a one-month option is **21 trading days, Δt = 1/252**
(the paper uses 30 calendar days, Δt = 1/365). A trading day is a day with an NSE F&O file or an
NSE index-close file (docs/01-data.md).

## 9.2 Volatility σ (Eq. 1)

For each 21-day window we measure **realised volatility over the 63 trading days before the window
starts** (annualised with √252). Only past data is used, so the backtest never sees the future.

- The simulation experiment uses the **median** σ.
- The backtest networks are trained with σ **drawn per path** uniformly between the 5th and 95th
  percentiles, so one network can hedge calm and stormy months. σ is also given to the network as
  an input, exactly like the paper's features include volatility.
- India VIX is reported only as a sanity check (it is forward-looking, so it usually sits above
  realised volatility).

On the 195 windows (April 2010 to November 2026): median σ = 0.142, 5th–95th percentile 0.084–0.225, correlation with India VIX 0.72 (`results/calibration/calibration.md`).

## 9.3 Proportional cost c (Eq. 2)

The paper charges c × |change in position| × price. For a NIFTY hedge with futures, one unit of
trading costs, as a fraction of the traded value:

```
c = STT/2 + stamp duty/2 + (exchange fee + SEBI fee) × (1 + GST) + half bid-ask spread
```

- **STT and stamp duty are one-sided** (STT on the sell leg, stamp on the buy leg). A hedge both buys
  and sells over its life, so we average them: half the rate per trade.
- **Exchange and SEBI fees** are charged on both sides, and GST is charged on top of them.
- **Half spread**: every trade crosses half the bid-ask spread. NSE publishes no free history
  of quotes, so the spread has to be set rather than read. Two published methods estimate it
  from daily high, low and close prices (Abdi and Ranaldo 2017; Corwin and Schultz 2012,
  `src/ndh/spread.py`). On NIFTY futures both fail: Corwin-Schultz gives a median of 20-50
  index points, hundreds of ticks, and Abdi-Ranaldo is exactly zero in about half the months.
  They track the day's price range, which is hundreds of times wider than the true spread
  (`results/calibration/spread_evidence.md`). So the half spread comes from the exchange's
  rules, in two cases:
  - **base: half a tick.** No quote can be tighter than one tick: 0.05 points, and 0.10 from
    April 2025 for index levels between 15,000 and 30,000 (NSE circular NSE/FAOP/67135). The
    near-month NIFTY future, one of the most traded index futures in the world, is assumed to
    be quoted at or near that minimum (no free quote data exists to confirm it). Main case.
  - **stress: 0.5 index points** (5-10 ticks), the earlier cautious assumption, for closes
    when liquidity is thinner.

  Every NIFTY experiment is run with both cases. (An earlier version of this page called
  0.5 points "one tick on each side". That was wrong: it is 5-10 ticks.)
- **Brokerage is excluded**: it is a flat fee per order with discount brokers, not proportional.

Every rate and its start date lives in `configs/market_rules.yaml`, with a source link. Tax changes
split history into **cost periods**, and each period gets its own c:

| Period | c, base (half a tick) | c, stress (0.5 points) |
| --- | --- | --- |
| Jan 2010 - May 2013 | 1.23e-4 | 2.11e-4 |
| Jun 2013 - Mar 2023 | 0.86e-4 | 1.32e-4 |
| Apr 2023 - Sep 2024 | 0.97e-4 | 1.19e-4 |
| Oct 2024 - Mar 2026 | 1.34e-4 | 1.52e-4 |
| Apr 2026 onwards | 2.84e-4 | 3.02e-4 |

Taxes dominate: the spread matters most in the early years, when the index level was low.

Each period's c is computed at its middle day and median level, and the networks are trained at
that c. Each backtest window is then charged its own c, from its own start date and level. So
within a period the two differ slightly. The largest case: from October 2024 to 14 April 2025 the
tick was still 0.05, so those windows pay about 1.326e-4 while the period's networks were
trained at 1.336e-4 (the 0.10 tick of the period's middle). The difference is under 1% of c. All
of these sit inside the paper's grid (4.5e-5 to 6.7e-3); the base costs are marked as vertical
lines on the NIFTY simulation plots.

## 9.4 Configs written

- `nifty_sim.yaml`: inherits the paper's set-up, σ = median, 21/252 grid, the paper's cost grid plus
  `nifty_costs` markers. This answers: *does the band network still beat the feed-forward network
  at NIFTY's volatility and costs?*
- `nifty_backtest.yaml`: σ range, costs `[0, base c of each period, stress c of each period]`,
  and a `periods` table giving each period's two cost indices (`index`, `index_stress`).
  Phase 10 picks the right network for each real window by its date and cost case.

## 9.5 Results of the NIFTY-calibrated simulation

<!-- REPORT:NIFTYSIM:START -->
The paper's experiment rerun with NIFTY's volatility (median σ) and 21-trading-day months, over the paper's 22 costs.

| Option | Band ≤ feed-forward (loss) | Clearly lower | Clearly higher | Verdict |
| --- | --- | --- | --- | --- |
| European | 22/22 | 19 | 0 | holds |
| Lookback | 21/22 | 21 | 0 | holds |

Prices at the grid cost nearest each tax period's real NIFTY cost (base case):

| NIFTY cost | Grid cost | No-transaction band network | Feed-forward network | Whalley-Wilmott |
| --- | --- | --- | --- | --- |
| 1.23e-04 | 1.23e-04 | 0.016396 | 0.016422 | 0.016416 |
| 8.60e-05 | 9.61e-05 | 0.016380 | 0.016400 | 0.016395 |
| 9.73e-05 | 9.61e-05 | 0.016380 | 0.016400 | 0.016395 |
| 1.34e-04 | 1.23e-04 | 0.016396 | 0.016422 | 0.016416 |
| 2.84e-04 | 2.61e-04 | 0.016468 | 0.016515 | 0.016512 |

Figures: `results/nifty_sim/fig2_european.png` and the others there.
<!-- REPORT:NIFTYSIM:END -->

## Assumptions to remember

| Assumption | Why | Effect if wrong |
| --- | --- | --- |
| 63-day look-back | One quarter is a common choice | σ lags sudden regime changes (e.g. March 2020) |
| Half spread = half a tick (stress: 0.5 points) | Quotes cannot be tighter than a tick; daily-data estimators cannot resolve it | Both cases are run; the stress case shows the effect |
| Brokerage excluded | Flat fee, not proportional | Small per-trade cost ignored |
| One-sided taxes averaged | Hedge buys and sells | Slight mis-statement per individual trade |
| Zero interest rate | The paper uses r = 0 | Futures carry is ignored in the simulation |
