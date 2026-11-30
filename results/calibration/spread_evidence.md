# Why the bid-ask spread is set from the tick size

NSE publishes no free history of bid and ask quotes. Two published methods estimate the
spread from daily high, low and close prices: Abdi and Ranaldo (2017) and Corwin and
Schultz (2012) (`src/ndh/spread.py`). Run on the front-month NIFTY future, month by
month, they give (full spread, index points):

| Period | Months | Tick | Abdi-Ranaldo median | Months at zero | Corwin-Schultz median |
| --- | --- | --- | --- | --- | --- |
| 2010-01-04 to 2013-05-31 | 41 | 0.05 | 10.3 | 39% | 19.5 |
| 2013-06-03 to 2023-03-31 | 118 | 0.05 | 0.0 | 60% | 23.8 |
| 2023-04-03 to 2024-09-30 | 18 | 0.05 | 0.0 | 56% | 35.8 |
| 2024-10-01 to 2026-03-30 | 18 | 0.10 | 0.0 | 72% | 49.4 |
| 2026-04-01 to 2026-11-27 | 8 | 0.10 | 62.5 | 25% | 52.4 |

These are not spreads. Tens of index points would be hundreds of ticks on the most
traded index future in India, and Corwin-Schultz rises with the index level and with
volatility. Abdi-Ranaldo is exactly zero in about half the months. Both methods compare
the day's price range with what volatility alone would produce; when the true spread is
a few ticks and the daily range is hundreds of ticks, the spread is far below what they
can resolve, and they return the noise in the range.

So the cost model takes the half spread from the exchange's rules instead:

- **base: half a tick.** No quote can be tighter than one tick (0.05 points; 0.10 from
  April 2025 for index levels between 15,000 and 30,000, NSE circular NSE/FAOP/67135).
  The near-month NIFTY future is assumed to be quoted at or near that minimum (no free
  quote data exists to confirm it).
- **stress: 0.5 points** (5-10 ticks), the earlier cautious
  assumption, for days when liquidity at the close is thinner.

Every NIFTY experiment uses both (`calibration.md`), so the effect of this choice is
visible rather than hidden.
