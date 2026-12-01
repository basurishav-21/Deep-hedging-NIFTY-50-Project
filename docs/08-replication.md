# Phase 8: Replicating the paper's experiments (paper Section 5)

**What this phase does:** runs the paper's full grid of experiments and compares every number with
the paper's Tables B1, B2, B4 and Figures 2–6 and A1. Code: `src/ndh/experiment.py`,
`src/ndh/paper_values.py`, `scripts/run_sweep.py`, `scripts/make_figures.py`,
`notebooks/kaggle_runner.ipynb`. Tests: `tests/test_replication.py`.

## 1. The grid

| Dimension | Values | Paper |
| --- | --- | --- |
| Option | European (K = 1), lookback (K = 1.03) | §5.1, §5.2 |
| Method | band network, feed-forward network, Whalley–Wilmott | §5 (i)–(iii) |
| Cost c | 0 and e⁻¹⁰ … e⁻⁵ (22 values) | §5 |
| Seed | 0–4 | Fig. 2 caption |
| Training | 1,000 iterations × 50,000 fresh paths, Adam lr = 10⁻³, λ = 1 | §5 |
| Evaluation | 20 fresh batches of 50,000 paths | Fig. 2 caption |
| Appendix A | lr = 10⁻² and 10⁻⁴; European; c = 5.5×10⁻⁴ and 6.7×10⁻³ | Fig. A1 |

That's 2 × 3 × 22 × 5 = **660 jobs**. The 220 Whalley–Wilmott jobs need no training and take
seconds.

**Which time grid.** The paper's tables come from the authors' 28-step grid (Phase 2), so the
**main run uses `configs/paper_authors_grid.yaml`**: that's the version whose numbers can be
compared digit for digit. It also copies the authors' notebook's slight drift (section 6.1).
`configs/paper_driftfree_grid.yaml` is the same grid without that drift: a second run (Kaggle
session 3, `results/replication_driftfree_grid/`) for the side-by-side comparison in section 5.

## 2. Running it

On the laptop the full grid would take about 160 hours, so it runs on a free **Kaggle GPU**:

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and choose
   `notebooks/kaggle_runner.ipynb`.
2. In the right-hand panel: **Accelerator → GPU T4 x2**, and **Internet → On**.
3. Give it the code. The easiest way is a **GitHub token**: on github.com go to Settings →
   Developer settings → Fine-grained tokens, with read access to this repository only. Then in
   Kaggle, **Add-ons → Secrets → add `GITHUB_TOKEN`**.
4. In cell 3 pick the session: `"replication"` (this phase, about 6 hours on two T4 GPUs),
   `"nifty"` (Phases 9-10, about 3.5 hours) or `"driftfree"` (section 6.1, about 6 hours).
5. **Save Version → Save & Run All (Commit).** It runs in the background, even with the laptop off.
6. When it finishes, open the version's **Output** tab and download `results.zip`. Unzip it into
   the project's `results/` folder, run `python scripts/make_report.py`, and commit.

The sweep is **resumable**: each finished job is written to `results.csv` straight away, and a
rerun skips it. On Kaggle the notebook runs two shards at once, one per GPU (`--shard 1/2` and
`--shard 2/2`), joins them with `scripts/merge_shards.py`, and stops starting jobs before
Kaggle's 12-hour limit (`--deadline`).

## 3. What gets compared (`make_figures.py`)

| Output | Paper | What it shows |
| --- | --- | --- |
| `fig2_european.png`, `fig5_lookback.png` | Figs. 2, 5 | Utility and price spread p(c) − p(0) vs cost, mean ± spread over 5 seeds |
| `fig4_european.png`, `fig6_lookback.png` | Figs. 4, 6 | Training loss vs iteration at c = 5.5×10⁻⁴ and 6.7×10⁻³ |
| `fig3_bands.png` | Fig. 3 | Learned band vs log-moneyness at T − t = 15 days, with Whalley–Wilmott and the delta |
| `figA1_lr*.png` | Fig. A1 | Learning curves at the other learning rates |
| `comparison.md` | Tables B1, B2, B4 | Our number, the paper's, the difference and the paper's ± for every cell, plus the claims checked one by one and the fitted c^(2/3) exponent |

**p(0)**, the reference for the price spread, is the zero-cost price of the Black–Scholes delta
hedge (§5.1). That's exactly our Whalley–Wilmott hedger at c = 0, whose band has zero width.

**The paper's tables** are typed in once (`paper_values.py`). A test checks them against each
other: for every row, log(Table B1 loss) must equal the Table B2 price, and it does to the 6
printed decimals. That confirms both our typing and the paper's internal consistency. Table B3 is
left out because it's a copy of B1. Table B4's band-network column disagrees with Figure 5, so for
the lookback we lean on the figures.

The figures don't reproduce the paper's styling. They use a colourblind-checked palette (blue for
the band network, orange for feed-forward, green for Whalley–Wilmott), a distinct marker per method,
and a legend, so colour is never the only cue.

## 4. Verified so far (before the full run)

A miniature end-to-end trial in development (4 costs, 2 seeds, 20 short iterations) exercised the
sweep, the resume and every figure. At that size:

- The zero-cost rows already land within a few millionths of Table B1.
- **Whalley–Wilmott (no training)** sits close to the paper: −0.000046 at c = 5.5×10⁻⁴. At the
  top cost it shows the same −0.00028 gap logged in Phase 7.
- The networks, trained for only 20 tiny iterations, are far off, as expected. The full run is
  what tests them.

## 5. Results

<!-- REPORT:REPLICATION:START -->
Run: 5 seeds per cell, 22 costs, both options (`results/replication_authors_grid`).

| Paper's claim | Rule (fixed in advance) | Result | Verdict |
| --- | --- | --- | --- |
| European: band network has the lowest loss (highest utility) | band ≤ feed-forward at ≥ 90% of costs and never worse by > 2 standard errors | lower at 21/22 costs, clearly lower at 21, clearly higher at 0 | holds |
| Lookback: band network has the lowest loss (highest utility) | band ≤ feed-forward at ≥ 90% of costs and never worse by > 2 standard errors | lower at 21/22 costs, clearly lower at 21, clearly higher at 0 | holds |
| Numbers match Table B1 (European loss) | ≥ 80% of cells within 2 standard errors | 27/66 cells: No-transaction band network 4/22 (largest gap 0.000098); Feed-forward network 18/22 (largest gap 0.000292); Whalley-Wilmott 5/22 (largest gap 0.000249) | not reproduced within error |
| Numbers match Table B2 (European price) | ≥ 80% of cells within 2 standard errors | 27/66 cells: No-transaction band network 4/22 (largest gap 0.000096); Feed-forward network 18/22 (largest gap 0.000285); Whalley-Wilmott 5/22 (largest gap 0.000243) | not reproduced within error |
| European: it learns not to hedge at high cost | band price flat (within 2×10⁻⁵) from some cost on; paper: from about 1.5e-03 | flat from c = 1.17e-03; level 0.022579 (paper 0.022675, drift-free exact 0.022665, with the notebook's drift 0.022608) | holds |
| Lookback: it learns not to hedge at high cost | band price flat (within 2×10⁻⁵) from some cost on; paper: from about 1.5e-03 | flat from c = 7.10e-04 | holds |
| European, c = 5.5e-04: band network trains faster | fewer iterations for the 20-iteration average loss to come within 10⁻⁴ of the better network's final loss | band 56, feed-forward 616 | holds |
| European, c = 6.7e-03: band network trains faster | fewer iterations for the 20-iteration average loss to come within 10⁻⁴ of the better network's final loss | band 83, feed-forward not within 1000 | holds |
| Lookback, c = 5.5e-04: band network trains faster | fewer iterations for the 20-iteration average loss to come within 10⁻⁴ of the better network's final loss | band 81, feed-forward not within 1000 | holds |
| Lookback, c = 6.7e-03: band network trains faster | fewer iterations for the 20-iteration average loss to come within 10⁻⁴ of the better network's final loss | band 105, feed-forward not within 1000 | holds |
| European, No-transaction band network: price spread grows like c^(2/3) | fitted exponent for c ≤ e⁻⁷ within 2/3 ± 0.15 | 0.71 | holds |
| European, Feed-forward network: price spread grows like c^(2/3) | fitted exponent for c ≤ e⁻⁷ within 2/3 ± 0.15 | 0.69 | holds |
| European, Whalley-Wilmott: price spread grows like c^(2/3) | fitted exponent for c ≤ e⁻⁷ within 2/3 ± 0.15 | 0.79 | holds |

Every cell, ours against the paper's: `results/replication_authors_grid/comparison.md`. Figures: `results/replication_authors_grid/fig2_european.png` (Fig. 2), `fig3_bands.png` (Fig. 3), `fig4_european.png` (Fig. 4), `fig5_lookback.png` and `fig6_lookback.png` (Figs. 5-6), `figA1_lr*.png` (Fig. A1).

**With and without the notebook's drift (docs/08 section 6.1)**

| Simulation | Table B2 cells within 2 standard errors | Band network's no-hedge level (paper 0.022675) |
| --- | --- | --- |
| notebook's drift (main run) | 27/66 | 0.022579 |
| drift-free | 45/66 | 0.022637 |

The run with more cells within error is the closer match to how the paper's tables were made.

<!-- REPORT:REPLICATION:END -->

## 6. Four things the paper doesn't say, found while replicating

The first, that the paper's tables use 28 hedging steps rather than 30, is in section 1
(*Which time grid*). The other three follow.

### 6.1 The authors' notebook drifts; the paper's tables seem not to

Eq. 1 has no drift, so the expected final price is exactly 1. The authors' public notebook
builds prices as exp(σW − σ²t/2) with W summed over 28 steps but t running to 30 days. The
expected final price is then exp(−σ² × 2/365 / 2) = 0.99989: a small downward drift. Our
"authors" grid copies this so as to match their code.

The paper's own numbers point the other way. At high costs the band network learns not to hedge
at all (Table B1 repeats one value from c ≈ 1.5×10⁻³), so its price there is just the risk of the
bare option. That value can be computed exactly (numerical integration):

| Simulation | Price of not hedging (λ = 1) |
| --- | --- |
| Paper, Table B2 (mean ± sd over 5 seeds) | 0.022675 ± 0.000032 |
| 28 steps, drift-free | 0.022665 |
| 28 steps, the notebook's drift (our main run) | 0.022608 |

The paper sits on the drift-free value, about 4.7 standard errors from the notebook's. So the
tables were most likely made with a drift-free simulation, and the public notebook is a later or
different version. The effect on our numbers is small (prices up to about 1×10⁻⁴ lower at high
costs, nothing at zero cost), and every method meets the same prices, so the comparisons between
methods are unaffected. `configs/paper_driftfree_grid.yaml` reruns the whole grid without the
drift (Kaggle session 3). It confirms the reading above: 45 of 66 Table B2 prices fall within 2
standard errors of the paper's, against 27 with the drift, and the band network's no-hedge level
rises from 0.022579 to 0.022637 (section 5). That still falls short of the 80% rule, so some
smaller difference in set-up remains; the paper's conclusions hold in both runs.

### 6.2 The paper's Whalley–Wilmott numbers use a narrower band than its Eq. 20

Phase 7 found our Whalley–Wilmott losses below Table B1 at high costs. Testing the possible
causes (30 Nov, 3 seeds × 20 batches of 50,000 paths each; difference = ours − paper, in 10⁻⁶):

| Cost c | Paper sd | Notebook drift, Eq. 20 | Drift-free, Eq. 20 | Drift-free, band × 0.874 |
| --- | --- | --- | --- | --- |
| 5.5×10⁻⁴ | 14 | −28 | −11 | −3 |
| 1.9×10⁻³ | 23 | −83 | −48 | +12 |
| 4.1×10⁻³ | 29 | −148 | −104 | −2 |
| 6.7×10⁻³ | 33 | −229 | −180 | −35 |

The drift explains about a quarter of the gap. The rest shrinks to within about one paper
standard deviation at every cost tested (just outside at the highest: −35 against 33) if the
band is narrower by the factor (2/3)^(1/3) = 0.874. That is Eq. 20 without its 3/2:
(c S Γ² / λ)^(1/3) instead of (3 c S Γ² / (2λ))^(1/3), or equivalently Eq. 20 with λ = 1.5.
Narrower and wider bands both move away from the paper (at c = 1.9×10⁻³ and 6.7×10⁻³: factor 0.75
gives +98 and +185, factor 1.26 gives −94 and −362).

So the paper's benchmark column was most likely computed with that narrower band. Eq. 20 as
printed is the theory (Whalley and Wilmott 1997), so our code keeps it; with it, Whalley–Wilmott
does slightly *better* than the paper reports at high costs. This leaves the paper's main claim,
band network against feed-forward network, untouched: both networks are trained and scored the
same way.

### 6.3 The lookback's greeks assume continuous monitoring

The lookback pays the maximum of the daily prices, but the paper's "numerically computed"
Black–Scholes delta and gamma most likely come from the continuous-monitoring formula, as in the
authors' library. That formula overvalues the daily lookback by 13–17% (docs/04-pricing.md). We
now also have daily-monitoring greeks (Broadie–Glasserman–Kou correction,
`ndh.greeks.lookback_call_price_daily`): on 400,000 simulated paths, the corrected value is
within 1.0-1.3% of the true daily value (continuous formula: 13-17% too high). `scripts/lookback_benchmark.py` runs Whalley–Wilmott
for the lookback both ways against Table B4.

A first full-size run with the continuous greeks (all 22 costs, 5 seeds × 20 batches of 50,000
paths, on CPU, 30 Nov) already shows the pattern of section 6.2, much amplified:

| Cost c | Paper (Table B4) | Ours, continuous greeks | Ours − paper (10⁻⁶) |
| --- | --- | --- | --- |
| 0 | 0.018053 | 0.018067 | +14 |
| 7.5×10⁻⁵ | 0.018170 | 0.018153 | −17 |
| 5.5×10⁻⁴ | 0.018547 | 0.018366 | −181 |
| 1.5×10⁻³ | 0.018964 | 0.018434 | −530 |
| 6.7×10⁻³ | 0.020775 | 0.018347 | −2,428 |

At low costs we match. As costs rise our band widens until, from c ≈ 4×10⁻³ (identical prices
from there on), it never trades, and our price settles at the price of not hedging (0.01835). The paper's column keeps rising to 0.020775, above
that: its Whalley–Wilmott keeps trading and pays for it, as a narrower band would (section 6.2).
Table B4's band-network column is already known to disagree with Figure 5, so the lookback is
judged on the figures. The run with daily greeks, and this table for all costs, come from
`scripts/lookback_benchmark.py`, run on CPU on 1 Dec 2026. (The same step in Kaggle session 2
failed on the GPU: the daily greeks built one helper value on the CPU. Fixed the same day in
`ndh.greeks`, with a regression test that runs wherever a GPU is available.)

<!-- REPORT:LOOKBACK:START -->
| Cost c | Paper (Table B4) | Ours, continuous greeks | Ours, daily greeks |
| --- | --- | --- | --- |
| 0.00e+00 | 0.018053 | 0.018067 | 0.018033 |
| 4.54e-05 | 0.018133 | 0.018128 | 0.018104 |
| 5.83e-05 | 0.018150 | 0.018140 | 0.018117 |
| 7.49e-05 | 0.018170 | 0.018153 | 0.018132 |
| 9.61e-05 | 0.018193 | 0.018170 | 0.018149 |
| 1.23e-04 | 0.018222 | 0.018189 | 0.018169 |
| 1.58e-04 | 0.018256 | 0.018212 | 0.018192 |
| 2.03e-04 | 0.018297 | 0.018237 | 0.018217 |
| 2.61e-04 | 0.018346 | 0.018266 | 0.018245 |
| 3.35e-04 | 0.018403 | 0.018297 | 0.018275 |
| 4.31e-04 | 0.018470 | 0.018331 | 0.018307 |
| 5.53e-04 | 0.018547 | 0.018366 | 0.018337 |
| 7.10e-04 | 0.018635 | 0.018397 | 0.018361 |
| 9.12e-04 | 0.018731 | 0.018421 | 0.018378 |
| 1.17e-03 | 0.018839 | 0.018433 | 0.018386 |
| 1.50e-03 | 0.018964 | 0.018434 | 0.018382 |
| 1.93e-03 | 0.019113 | 0.018419 | 0.018366 |
| 2.48e-03 | 0.019296 | 0.018387 | 0.018349 |
| 3.18e-03 | 0.019533 | 0.018352 | 0.018347 |
| 4.09e-03 | 0.019849 | 0.018347 | 0.018347 |
| 5.25e-03 | 0.020256 | 0.018347 | 0.018347 |
| 6.74e-03 | 0.020775 | 0.018347 | 0.018347 |

Mean distance to the paper: continuous 0.000492, daily 0.000516. Closer: the continuous greeks.
<!-- REPORT:LOOKBACK:END -->
