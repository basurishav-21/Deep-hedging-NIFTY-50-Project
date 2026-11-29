# Phase 4: Hedging and pricing (paper Section 2.3)

**What this phase does:** connects the market (Phase 2) and the risk score (Phase 3) into the
paper's central question: *if a dealer sells an option and hedges it, what price should they
charge?* It also builds the Black–Scholes "greeks" that the networks and the benchmark need.
Code: `src/ndh/pnl.py`, `src/ndh/greeks.py`. Tests: `tests/test_pnl.py`, `tests/test_greeks.py`.

## 1. Money left at the end: Eqs. (4) and (5)

```text
P(−Z, S, δ) = −Z(S) + Σ δ_{t_i} · (S_{t_{i+1}} − S_{t_i}) − C_T(S, δ)
```

Three parts, for each simulated future:

1. **−Z:** what the dealer owes the customer at maturity (the option's payoff).
2. **Σ δ ΔS:** the profit or loss from holding δ shares of the stock each day (Eq. 5).
3. **−C_T:** the total trading cost (Eq. 2, Phase 2).

Worked example (a test): prices 1.0 → 1.1 → 0.9, holding 0.5 then 0.2 shares, c = 1%, payoff 0.05.
Gains = 0.5 × 0.1 + 0.2 × (−0.2) = 0.01. Cost = 0.0083. Money left = −0.05 + 0.01 − 0.0083 = **−0.0483**.
Our function also matches pfhedge's profit-and-loss function exactly.

## 2. The best possible hedge: Eq. (6) and Proposition 2.8

```text
π(−Z) = inf over all strategies δ of ρ(P(−Z, S, δ))
```

The lowest risk any hedging strategy can achieve. Searching "all strategies" is the networks' job
(Phases 5–6). Here we test the rules of **Proposition 2.8**: the best achievable risk behaves like
a risk measure too (non-increasing, convex, cash-equivalent).

To test the rules *exactly* we search a simple family where the best member can be found with
certainty: "h × the delta hedge", for any number h. This family is closed under mixing, which is
what the proof of Prop. 2.8 needs, so all three rules must hold for it, and they do. The general
search over all strategies is tested through training in Phases 5–8.

## 3. The fair price: Eq. (7)

```text
p(Z) = π(−Z) − π(0)
```

The **indifference price**: the dealer is equally happy selling the option for p and hedging it,
or not selling at all. π(0) is the best risk with *no* option sold. In our simulated market it is
exactly 0, because prices have no drift: trading without a reason only adds cost. A test confirms
that the best scaled hedge with no liability is "don't trade" with zero risk. (Real NIFTY prices
do drift, so in the Phase 10 backtest π(0) is computed rather than assumed.)

## 4. The Black–Scholes check: Proposition 2.10 and Remark 2.11

With **no trading cost**, holding the Black–Scholes delta (N(d₁) shares) almost perfectly replicates
the option. So the indifference price should be the textbook Black–Scholes price. Our results,
from 200,000 simulated paths:

| Time grid | Our price (c = 0) | Target | Match |
| --- | --- | --- | --- |
| Paper's stated 30 steps | ≈ 0.022874 | Black–Scholes 30 days: 0.022872 | ✓ |
| Authors' code, 28 steps | ≈ 0.022100 | **Paper's Table B2: 0.022101 ± 0.000004** | ✓ |

This is our first reproduction of a number printed in the paper, and it confirms the 28-step
finding from the plan.

## 5. The greeks (`greeks.py`)

- **Delta (Δ):** how many shares to hold so small price moves cancel out.
- **Gamma (Γ):** how fast delta changes when the price moves. Big gamma means lots of rebalancing.

The networks build their output around delta (Section 5), and the Whalley–Wilmott benchmark
(Eq. 20) needs both.

**European call:** the standard formulas with zero interest rate. They match pfhedge and match
their own derivatives computed automatically.

**Lookback call (fixed strike):** the paper only says the greeks were "numerically computed". We
use the exact price formula of Conze & Viswanathan (1991), with the interest rate set to zero. The
usual formula divides by the interest rate, so we took the limit by hand:

```text
L = max(M, K),  d₁ = [log(S/L) + σ²τ/2] / (σ√τ),  d₂ = d₁ − σ√τ

V = (M − K)⁺  +  S·N(d₁) − L·N(d₂)  +  S·[ N(d₁)·(log(S/L) + σ²τ/2) + σ√τ·φ(d₁) ]
```

The three parts are: the profit already locked in by the running maximum M; an ordinary call
struck at L; and the extra value of being paid the *maximum* instead of the final price. Delta and
gamma come from automatic differentiation of this formula. This is the same approach as the
authors' own library (pfhedge's `BSLookbackOption`), and our numbers match it to machine precision.

**Daily vs continuous checking: a documented gap.** The formula assumes the maximum is watched
*continuously*. The paper's lookback pays the maximum of the *daily* prices, which is lower:

| | Value of the lookback (S = M = 1, K = 1.03, 30 days) |
| --- | --- |
| Formula (continuous watching) | 0.0228 |
| Simulation, daily checks | about 0.0193–0.0195, roughly 15% lower |
| Formula + Broadie–Glasserman–Kou correction for daily checks | 0.0192, within about 1–2% of the simulation |

Our test confirms the correction explains the gap: within 1% for hourly checks, and within 2.5%
for daily checks, where the correction is known to be cruder. That also validates our formula
independently of pfhedge.

**Decision:** like pfhedge, we use the continuous formula's delta and gamma for the lookback. This
is the most faithful reading of how the authors computed them. The mismatch is part of why the
paper's lookback benchmark (Whalley–Wilmott) is imperfect, which Phase 8 will show. The correction
stays available as a documented alternative.

## What changes for NIFTY

Nothing in the code. σ, the time grid and c become NIFTY's. In the backtest the same
`terminal_wealth` function scores real NIFTY months, and π(0) is computed because real prices drift.
