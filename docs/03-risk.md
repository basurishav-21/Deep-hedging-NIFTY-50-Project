# Phase 3: Measuring risk (paper Section 2.2)

**What this phase does:** gives us a single number that says how bad a set of possible outcomes
is. Every later phase uses it: the networks learn by pushing this number down, and option prices
are built from it. Code: `src/ndh/risk.py`. Tests: `tests/test_risk.py`.

## 1. Utility (Definition 2.3)

A **utility** `u(x)` turns an amount of money `x` into "how happy you are with it". The paper asks
for two properties:

- **non-decreasing:** more money never makes you less happy;
- **concave:** each extra rupee adds a little less happiness than the one before. Losing ₹100
  hurts more than winning ₹100 pleases. That asymmetry is what "risk-averse" means.

The paper's choice (Example 2.6) is the **exponential utility** `u(x) = −exp(−λx)`, where λ is the
risk-aversion dial. The paper uses λ = 1.

## 2. From utility to a risk number: the optimized certainty equivalent (Eq. 3)

```text
ρ_u(X) = inf over w of { w − E[u(X + w)] }
```

In words: look for the amount of cash `w` that best balances "cash I set aside" against "how happy
I am with the outcome plus that cash". The best balance is the risk of X, measured in money.
`optimized_certainty_equivalent()` does exactly this search numerically, for any utility.

## 3. The three rules every risk number must follow (Proposition 2.5)

| Rule | Formula | Plain meaning | Our test |
| --- | --- | --- | --- |
| (i) Non-increasing | X₁ ≤ X₂ ⇒ ρ(X₁) ≥ ρ(X₂) | Ending with more money in every future is never riskier | 20 random cases × 3 values of λ |
| (ii) Convex | ρ(aX₁ + (1−a)X₂) ≤ aρ(X₁) + (1−a)ρ(X₂) | Mixing two positions is never riskier than the average of the two: diversification helps | 20 random pairs × 11 mixes × 3 λ |
| (iii) Cash equivalent | ρ(X + η) = ρ(X) − η | Adding a guaranteed ₹η lowers the risk by exactly ₹η. This is what lets risk be used as a price. | 4 amounts × 3 λ, exact to 10⁻¹² |

All three are checked on both the general Eq. (3) and the fast formula below.

## 4. The entropic risk measure (Example 2.6)

With exponential utility, the search in Eq. (3) has a closed-form answer:

```text
ρ(X) = (1/λ) · log E[exp(−λX)]
```

This is what training uses. `entropic_risk()` computes it with the **log-sum-exp trick**. A large
loss such as X = −1000 would make `exp(1000)`, which overflows a computer, and the trick rearranges
the sum so that never happens. It is also differentiable, so the networks can learn from it.

**Reading the paper's tables.** The paper reports E[exp(−λX)] (about 1.0223), not ρ itself:

- Figures 4 and 6 call it "Loss";
- Tables B1 and B3 report its negative as "Utility" (−1.0223).

To convert: ρ = log(loss)/λ. For example, Table B1's −1.022347 at zero cost gives
log(1.022347) = **0.022101**, exactly the zero-cost price in Table B2. Our test checks this.

## 5. A gap in the paper: the utility needs normalising

The tests uncovered a small inconsistency in Example 2.6. If you put the utility **exactly as
printed**, `u(x) = −exp(−λx)`, into Eq. (3), you do not get the entropic risk measure. You get it
**plus a constant**:

```text
Eq. (3) with u(x) = −exp(−λx)  =  entropic risk + (1 + log λ)/λ      (= entropic + 1 when λ = 1)
```

Eq. (3) gives exactly the entropic formula only when the utility is **normalised** so that
u(0) = 0 and u′(0) = 1. That is the convention in Ben-Tal & Teboulle (2007), the paper's own
source for Eq. (3):

```text
u(x) = (1 − exp(−λx)) / λ
```

This is the same preference (the same happiness ranking of outcomes), just rescaled.

**Does it matter? No, for three reasons:**

1. **Prices:** the constant is the same for every X, so it cancels in the price
   p = π(−Z) − π(0) (Eq. 7).
2. **Hedging strategy:** adding a constant doesn't change which strategy has the lowest risk.
3. **Training:** the networks train on E[exp(−λX)], which ranks strategies identically.

So the paper's results are unaffected. We implement both utilities and test both identities.

## What the tests prove

- Both utilities satisfy Definition 2.3: non-decreasing and concave.
- Eq. (3) with the normalised utility equals the entropic formula to 10⁻⁸, for λ = 0.5, 1 and 3.
- Eq. (3) with the printed utility equals entropic + (1 + log λ)/λ, also to 10⁻⁸.
- All three rules of Proposition 2.5 hold.
- A guaranteed amount has risk equal to minus that amount.
- Risk is never below the average loss, so uncertainty always costs something.
- No overflow on huge losses.
- Gradients exist and sum to −1, which is cash equivalence written as a derivative.
- Converting Table B1's numbers gives Table B2's.
- Results match pfhedge's implementation to 10⁻¹².
