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
compared digit for digit. The paper's stated 30-step grid is an optional second run.

## 2. Running it

On the laptop the full grid would take about 160 hours, so it runs on a free **Kaggle GPU**:

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and choose
   `notebooks/kaggle_runner.ipynb`.
2. In the right-hand panel: **Accelerator → GPU T4 x2**, and **Internet → On**.
3. Give it the code. The easiest way is a **GitHub token**: on github.com go to Settings →
   Developer settings → Fine-grained tokens, with read access to this repository only. Then in
   Kaggle, **Add-ons → Secrets → add `GITHUB_TOKEN`**.
4. **Save Version → Save & Run All (Commit).** It runs in the background, even with the laptop off.
5. When it finishes, open the version's **Output** tab and download `results.zip`. Unzip it into
   the project's `results/` folder and commit.

The sweep is **resumable**: each finished job is written to `results.csv` straight away, and a
rerun skips it. `--shard k/n` splits the grid across several sessions or machines.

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

*To be filled in from the Kaggle run.*
