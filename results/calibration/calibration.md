# NIFTY calibration (Phase 9)

Windows: 195 non-overlapping 21-trading-day windows, 2010-04-08 to 2026-11-17.

## Volatility sigma (63-day realised, annualised, measured before each window)

| 5th pct | 25th | median | 75th | 95th |
| --- | --- | --- | --- | --- |
| 0.084 | 0.112 | 0.142 | 0.176 | 0.225 |

India VIX at window starts: median 0.163; correlation with realised sigma 0.72. (VIX is forward-looking and usually sits above realised volatility.)

- NIFTY simulation (step 9.3) uses the median, sigma = 0.1415 (the paper uses 0.20).
- Backtest networks (step 9.4) train with sigma drawn per path from [0.0839, 0.2247], the 5th to 95th percentile.

## Cost rate c per tax period

c = STT/2 + stamp/2 + (exchange + SEBI) x (1 + GST) + half spread / level.

Half spread: **base** = half a tick (the smallest a quote allows); **stress** = 0.5 index points. Why: `spread_evidence.md`.

| From | To | Days | Median NIFTY | Tick | STT | Stamp | Exch+SEBI+GST | Half spread (base) | **c base** | Half spread (stress) | **c stress** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2010-01-04 | 2013-05-31 | 849 | 5,413 | 0.05 | 8.50e-05 | 1.00e-05 | 2.36e-05 | 4.62e-06 | **1.23e-04** | 9.24e-05 | **2.11e-04** |
| 2013-06-03 | 2023-03-31 | 2425 | 10,360 | 0.05 | 5.00e-05 | 1.00e-05 | 2.36e-05 | 2.41e-06 | **8.60e-05** | 4.83e-05 | **1.32e-04** |
| 2023-04-03 | 2024-09-30 | 367 | 21,462 | 0.05 | 6.25e-05 | 1.00e-05 | 2.36e-05 | 1.16e-06 | **9.73e-05** | 2.33e-05 | **1.19e-04** |
| 2024-10-01 | 2026-03-30 | 369 | 24,766 | 0.10 | 1.00e-04 | 1.00e-05 | 2.16e-05 | 2.02e-06 | **1.34e-04** | 2.02e-05 | **1.52e-04** |
| 2026-04-01 | 2026-11-27 | 163 | 23,985 | 0.10 | 2.50e-04 | 1.00e-05 | 2.16e-05 | 2.08e-06 | **2.84e-04** | 2.08e-05 | **3.02e-04** |

Every c, base or stress, lies between 8.60e-05 and 3.02e-04: inside the paper's cost grid (4.5e-5 to 6.7e-3).
