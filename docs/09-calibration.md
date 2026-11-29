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
| `results/calibration/windows_calibrated.csv` | Each backtest window with its own σ and c |
| `configs/nifty_sim.yaml` | Simulation experiment: the paper's set-up with NIFTY's σ and time grid |
| `configs/nifty_backtest.yaml` | Networks for the real-path backtest (Phase 10) |

## 9.1 Time grid

NIFTY trades about 252 days a year, so a one-month option is **21 trading days, Δt = 1/252**
(the paper uses 30 calendar days, Δt = 1/365). Only weekdays with an F&O file count as trading days.

## 9.2 Volatility σ (Eq. 1)

For each 21-day window we measure **realised volatility over the 63 trading days before the window
starts** (annualised with √252). Only past data is used, so the backtest never sees the future.

- The simulation experiment uses the **median** σ.
- The backtest networks are trained with σ **drawn per path** uniformly between the 5th and 95th
  percentiles, so one network can hedge calm and stormy months. σ is also given to the network as
  an input, exactly like the paper's features include volatility.
- India VIX is reported only as a sanity check (it is forward-looking, so it usually sits above
  realised volatility).

Preview on 194 windows (2010–2026): median σ ≈ 0.14, 5th–95th ≈ 0.08–0.24, correlation with VIX ≈ 0.71.

## 9.3 Proportional cost c (Eq. 2)

The paper charges c × |change in position| × price. For a NIFTY hedge with futures, one unit of
trading costs, as a fraction of the traded value:

```
c = STT/2 + stamp duty/2 + (exchange fee + SEBI fee) × (1 + GST) + half bid-ask spread
```

- **STT and stamp duty are one-sided** (STT on the sell leg, stamp on the buy leg). A hedge both buys
  and sells over its life, so we average them: half the rate per trade.
- **Exchange and SEBI fees** are charged on both sides, and GST is charged on top of them.
- **Half spread**: we assume 0.5 index points (one tick on each side of a liquid future),
  divided by the NIFTY level. This is an assumption and is stated on every plot.
- **Brokerage is excluded**: it is a flat fee per order with discount brokers, not proportional.

Every rate and its start date lives in `configs/market_rules.yaml`, with a source link. Tax changes
split history into **cost periods**, and each period gets its own c (from about 1.2e-4 to 3.0e-4).
All of these sit inside the paper's grid (4.5e-5 to 6.7e-3), so they are marked as vertical lines
on the replication plots.

## 9.4 Configs written

- `nifty_sim.yaml`: inherits the paper's set-up, σ = median, 21/252 grid, the paper's cost grid plus
  `nifty_costs` markers. This answers: *does the band network still beat the feed-forward network
  at NIFTY's volatility and costs?*
- `nifty_backtest.yaml`: σ range, costs `[0, c_period1, c_period2, ...]`, and a `periods` table.
  Cost index k + 1 is the network trained for tax period k; Phase 10 picks the right network
  for each real window by its date.

## Assumptions to remember

| Assumption | Why | Effect if wrong |
| --- | --- | --- |
| 63-day look-back | One quarter is a common choice | σ lags sudden regime changes (e.g. March 2020) |
| 0.5-point half spread | Liquid front-month future | Real c could be higher in illiquid moments |
| Brokerage excluded | Flat fee, not proportional | Small per-trade cost ignored |
| One-sided taxes averaged | Hedge buys and sells | Slight mis-statement per individual trade |
| Zero interest rate | The paper uses r = 0 | Futures carry is ignored in the simulation |
