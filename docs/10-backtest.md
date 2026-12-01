# 10 · Backtest on real NIFTY months (Phase 10)

The paper tests its hedgers on simulated prices only. This phase asks the question a trading
desk would ask: **if we had used each hedger on NIFTY since 2010, month by month, what would
have happened?** Nothing in the hedgers changes; only the prices they meet are real.

Run it on the laptop once the NIFTY networks from Kaggle (`SESSION = "nifty"`) are unzipped
into `results/nifty_backtest/`:

```bash
python scripts/backtest_nifty.py
```

It writes `results/backtest/backtest.md` (the report) plus tables and two figures.

## 10.1 The windows

Every non-overlapping block of **21 trading days** from 2010 to 2026 is one test (about 195
windows; Phase 1 builds them, Phase 9 attaches their volatility and cost). In each window:

- The dealer sells the paper's option at the first close. The price is set to 1, so a window
  starting at NIFTY 24,000 is treated exactly like one starting at 5,000 (normalised units).
  The options are a European call with K = 1 and a lookback call with K = 1.03.
- The hedger rebalances once a day at the close, 21 times, and the option settles at the last
  close.
- The hedger knows only what it would have known: the prices so far, and σ, the realised
  volatility of the 63 trading days *before* the window.
- Each window pays its own cost rate c: the taxes in force that day, plus half the bid–ask spread
  (base case: half a tick; stress case: 0.5 index points; docs/09).

## 10.2 The hedgers

| Hedger | What it does | Trained? |
| --- | --- | --- |
| No-transaction band network | The paper's method (Eqs. 12-13) | Yes, on Kaggle, 3 seeds |
| Feed-forward network | The paper's comparison network (Eq. 9) | Yes, on Kaggle, 3 seeds |
| Whalley-Wilmott | The analytic band of Eq. 20, using each window's c and σ | No |
| Black-Scholes delta | Holds delta every day, ignoring costs (Remark 2.11) | No |
| No hedge | Holds nothing: shows how much risk hedging removes | No |

The networks were trained on simulated prices with σ drawn per path from NIFTY's range
(Phase 9), one network per **tax period**. Each window uses the network for the period it
starts in (`configs/nifty_backtest.yaml`: cost index k + 1 = period k).

## 10.3 Final wealth (Eq. 4 on a real path)

P = −payoff + hedge gains − transaction costs, exactly as in the paper, with costs paid on
every trade and the position free to close at maturity.

The number we compare is the paper's own risk measure, taken **across windows**:
ρ(P) = log mean exp(−P), with λ = 1. Lower is better. Mean P is negative for every hedger,
because the dealer pays the option and no premium is counted here. The question is which
hedger leaves the smallest and least risky loss.

**Why there is no π(0) term (Eq. 7):** real prices drift. The paper removes the gain that
trading alone would make (π(0)) to get a price. That term is identical for every hedger in a
window, so it cancels when hedgers are compared on the same windows. That comparison is what
the backtest reports.

## 10.4 Two ways to trade the hedge

- **Spot (main case):** trade at the index close, as the paper's market assumes.
- **Futures (robustness):** trade NIFTY futures at their close. On each day the hedger holds
  the contract with the nearest expiry *after* that day, so it rolls into the next contract on
  the expiry day. A roll sells the old contract and buys the new one, and both legs pay c.
  A window is left out if NSE's archive is missing a futures close it needs (4 of 195).

Two real-world effects that the paper's market does not have show up in the futures case:

1. **Rolls cost extra:** in a month with an expiry, the whole position trades twice.
2. **Carry:** NIFTY futures trade above spot by about the interest rate, and the gap closes by
   expiry. A long futures hedge therefore loses that gap. The paper assumes a zero interest
   rate, where the gap is zero. In the first run the delta hedge lost about 0.002 more
   (normalised) per window with futures than with spot. That is close to the carry expected on
   a half-unit position held for a month at Indian rates (0.5 × 6.5% × 21/252 ≈ 0.0027).

## 10.5 Uncertainty

One real month is one outcome, so each hedger's figure rests on about 195 outcomes. The report
gives a **95% paired bootstrap interval** for the difference in risk between the band network
and each other hedger:

1. Resample the windows with replacement, 2,000 times.
2. Recompute both risks on the same resample.
3. Read off the middle 95% of the differences.

If the interval excludes zero, the gap is unlikely to be luck. The networks' numbers are
averaged over the 3 training seeds, and their spread across seeds is shown too.

The report also breaks risk down by group of windows: each tax period, the low, middle and high
thirds of σ, and COVID (windows starting February to June 2020) against the rest. These groups
are small (10-70 windows), so read them as descriptive.

## 10.6 Rupees per lot

Every normalised amount is also reported in rupees per lot: the amount × the NIFTY level at the
window's start × the lot size in force (`ndh.units`). Lot sizes have changed six times since
2010 (`configs/market_rules.yaml`), so rupee figures from different years are not directly
comparable. The normalised figures are.

## 10.7 Robustness variants

`scripts/backtest_nifty.py` runs the backtest four times and writes `results/backtest/robustness.md`
with the band network's comparisons side by side:

| Variant | What changes | Why |
| --- | --- | --- |
| main | Base half spread (half a tick), realised σ, one window every 21 days | The main case |
| stress_spread | Half spread 0.5 index points, with networks trained for those costs | The spread can't be measured (docs/09) |
| vix_sigma | σ = India VIX at the window's start, for every hedger and the networks' input | Forward-looking instead of backward-looking volatility |
| overlapping | A window starting every 5 trading days (817 instead of 195) | More, but correlated, outcomes; intervals from a block bootstrap (blocks of 5 windows) |

## 10.8 Results

<!-- REPORT:BACKTEST:START -->
Main case: base spread, realised σ, non-overlapping months. Risk = ρ(P) across months; differences are band network minus the other hedger (negative: band less risky), with 95% paired bootstrap intervals.

| Option | Hedge price | Versus | Difference | 95% interval | Verdict |
| --- | --- | --- | --- | --- | --- |
| european | spot | Feed-forward network | -0.000080 | [-0.000455, +0.000313] | no clear difference |
| european | spot | Whalley-Wilmott | +0.000218 | [-0.000467, +0.000917] | no clear difference |
| european | spot | Black-Scholes delta | +0.001021 | [-0.000018, +0.002099] | no clear difference |
| european | spot | No hedge | -0.005617 | [-0.009078, -0.002116] | band network clearly less risky |
| european | futures | Feed-forward network | +0.000028 | [-0.000363, +0.000429] | no clear difference |
| european | futures | Whalley-Wilmott | +0.000387 | [-0.000272, +0.001119] | no clear difference |
| european | futures | Black-Scholes delta | +0.000766 | [-0.000325, +0.001824] | no clear difference |
| european | futures | No hedge | -0.003790 | [-0.007345, -0.000403] | band network clearly less risky |
| lookback | spot | Feed-forward network | +0.000022 | [-0.000571, +0.000619] | no clear difference |
| lookback | spot | Whalley-Wilmott | +0.000193 | [-0.000405, +0.000847] | no clear difference |
| lookback | spot | Black-Scholes delta | +0.002058 | [+0.000282, +0.003951] | band network clearly more risky |
| lookback | spot | No hedge | -0.004069 | [-0.006611, -0.001658] | band network clearly less risky |
| lookback | futures | Feed-forward network | -0.000188 | [-0.000816, +0.000433] | no clear difference |
| lookback | futures | Whalley-Wilmott | +0.000182 | [-0.000411, +0.000827] | no clear difference |
| lookback | futures | Black-Scholes delta | +0.001331 | [-0.000449, +0.003300] | no clear difference |
| lookback | futures | No hedge | -0.003455 | [-0.005964, -0.001066] | band network clearly less risky |

Average outcome per month in rupees per lot (spot hedge):

| Option | Hedger | Mean P, Rs/lot | Std P, Rs/lot | Mean cost, Rs/lot |
| --- | --- | --- | --- | --- |
| european | No-transaction band network | -12,366 | 9,993 | 58 |
| european | Feed-forward network | -12,476 | 10,587 | 85 |
| european | Whalley-Wilmott | -12,332 | 9,603 | 60 |
| european | Black-Scholes delta | -11,710 | 8,309 | 151 |
| european | No hedge | -16,054 | 23,106 | 0 |
| lookback | No-transaction band network | -5,825 | 9,745 | 32 |
| lookback | Feed-forward network | -5,690 | 8,587 | 87 |
| lookback | Whalley-Wilmott | -5,797 | 10,517 | 36 |
| lookback | Black-Scholes delta | -4,344 | 8,028 | 187 |
| lookback | No hedge | -8,248 | 16,800 | 0 |

The same comparisons under every variant (stress spread, VIX σ, overlapping months): `results/backtest/robustness.md`.
<!-- REPORT:BACKTEST:END -->

## Checks (tests/test_backtest.py)

- With one common cost rate, the backtest's wealth equals Eq. 4 from `ndh.pnl`.
- No hedge loses exactly the payoff and pays nothing.
- When futures equal spot and there is no roll, the futures result equals the spot result.
- A hand-worked roll on an expiry day: which contract is held each day, the gains, and both
  roll legs.
- A window missing a futures close is left out, never filled in.
- The bootstrap gives exactly zero for identical hedgers and finds a gap that is always there; the
  block bootstrap gives wider intervals for correlated windows.
- The stress case charges more and picks the stress networks; the VIX variant uses VIX where it
  exists and falls back to realised volatility where it doesn't.
- The full script runs end to end on synthetic data and writes every output.
