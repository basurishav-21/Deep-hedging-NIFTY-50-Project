# Phase 7: Why bands are optimal, and the benchmark (paper Section 4.2)

**What this phase does:** explains the paper's proof that band strategies are optimal, adds a tool
for checking it on trained networks, and builds the third method of every experiment, the
Whalley–Wilmott "asymptotic solution". Code: `src/ndh/hedgers/whalley_wilmott.py`,
`src/ndh/diagnostics.py`. Tests: `tests/test_whalley_wilmott.py`.

## 1. The proof in plain words (Proposition 4.1, Eqs. 14–19)

**Eq. (14), the setup.** Define ℓ_t, "how bad things look from here on if I hedge as well as
possible", given the price history, my current holding δ_t and the costs paid so far C_t. The best
strategy is whatever minimises ℓ.

**Eq. (15), one small time step** (the Hamilton–Jacobi–Bellman equation). Over a tiny step the
hedger can buy at rate y^buy or sell at rate y^sell. The equation says the best choice minimises:

```text
(∂ℓ/∂δ + c·∂ℓ/∂C)·S·y^buy  +  (−∂ℓ/∂δ + c·∂ℓ/∂C)·S·y^sell  +  [terms that don't depend on trading]
```

Read the two brackets as **"net pressure to buy"** and **"net pressure to sell"**:

- ∂ℓ/∂δ: how much holding one more share helps or hurts;
- c·∂ℓ/∂C: how much paying the fee for it hurts. Fees always hurt, so this part is ≥ 0.

**Eqs. (16)–(18), three cases.**

| Case | Condition | Best action |
| --- | --- | --- |
| (16) | Buying pays for itself (first bracket < 0) | Buy, as fast as possible |
| (17) | Selling pays for itself (second bracket < 0) | Sell, as fast as possible |
| (18) | Neither bracket is negative | **Do nothing** |

**Eq. (19), why there's no fourth case.** Adding the two brackets gives 2c·∂ℓ/∂C ≥ 0, so they can
never both be negative. You never want to buy *and* sell at the same moment.

**The band appears.** As δ increases, the buy-pressure bracket rises and the sell-pressure bracket
falls. (This is assumed in the paper, and justified for small c because ℓ is convex in δ.) So each
bracket crosses zero at exactly one point, called b_l and b_u, with b_l ≤ b_u:

- below b_l: buy up to b_l;
- above b_u: sell down to b_u;
- in between: do nothing.

That is exactly **clamp(δ, b_l, b_u)**, the rule the band network hard-wires.

**Fine print the paper states.** The argument needs a smooth payoff (Eq. 15 drops higher-order
terms), zero drift, and a monotonicity assumption on the brackets. The lookback's payoff depends
on the maximum, which is not fully smooth. So for the lookback, the paper's Figures 5–6 are an
experiment beyond the proof, as noted in the plan.

## 2. Checking the theory on a trained network (`diagnostics.py`)

If bands are optimal, the **feed-forward** network, which may learn any rule, should discover a
band shape by itself. `response_curve()` fixes a market state and asks the hedger: *for each
possible current holding, what will you hold next?*

- **A band strategy gives:** flat at b_l, then the 45° line (no trade), then flat at b_u. A test
  checks this shape exactly for Whalley–Wilmott.
- **Feed-forward network:** in Phase 8 we plot its curve after full training. A curve close to
  this flat–diagonal–flat shape is evidence for Prop. 4.1; a different shape would be worth
  discussing.

`band_vs_log_moneyness()` returns the band edges across prices at one time, the data behind the
paper's **Figure 3**.

## 3. The Whalley–Wilmott band (Remark 4.2, Eq. 20)

```text
Δ − b_l = b_u − Δ = ( 3·c·S·Γ² / (2λ) )^(1/3)
```

A ready-made band for small costs, from Whalley & Wilmott (1997). It's centred on the
Black–Scholes delta Δ, and its half-width grows with:

- the **cost** c, as c^(1/3): costlier trading means a wider band;
- the **gamma** Γ, as Γ^(2/3): where delta swings a lot, tolerate more drift;
- **less risk aversion** (smaller λ).

It needs no training. The paper calls it the "Asymptotic solution", the third line in every
figure. Ours matches pfhedge's band formula, and with c = 0 it reduces exactly to delta hedging.

## 4. Checking it against the paper's Table B1

Because Whalley–Wilmott needs no training, it's the first method we can compare *directly* with
the paper. These are European option results on the authors' 28-step grid: 20 batches of 50,000
paths, loss E[exp(−P)], lower is better.

| Cost c | Ours | Paper (Table B1) | Difference |
| --- | --- | --- | --- |
| 0 | 1.022354 | 1.022347 ± 0.000004 | +0.000008 |
| 4.5×10⁻⁵ | 1.022412 | 1.022410 ± 0.000008 | +0.000002 |
| 5.5×10⁻⁴ | 1.022759 | 1.022795 ± 0.000014 | −0.000036 |
| 1.5×10⁻³ | 1.023211 | 1.023291 ± 0.000021 | −0.000080 |
| 6.7×10⁻³ | 1.024925 | 1.025171 ± 0.000033 | −0.000247 |

- **At small costs** we match the paper within its error bars. A test now locks in the first three
  rows (c = 0, e⁻¹⁰, e⁻⁹).
- **At larger costs** our benchmark does slightly *better* than the paper's, by up to 0.00025 at
  the top cost. That's beyond Monte Carlo noise. Possible causes include a detail of how the
  authors fed time-to-maturity into gamma on their 28-step grid, or a different simulation
  set-up for this column. **Open question for Phase 8**, recorded in the plan.

## 5. Try it

```powershell
python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method whalley_wilmott
```

There's no training, just evaluation, so it finishes in seconds. Our run at dev size gave a loss of
1.02361 (price 0.02333). The band network after a short training gave 1.02368, and the
feed-forward network 1.02506. With full training (Phase 8) the paper expects the band network to
reach or beat Whalley–Wilmott.
