# Phase 2: The market (paper Section 2.1)

**What this phase does:** builds the simulated market the whole paper lives in. It has three
parts: how the price moves (Eq. 1), what trading costs (Eq. 2), and what the option pays
(Examples 2.1 and 2.2). Code: `src/ndh/market.py`. Tests: `tests/test_market.py`.

## 1. How the price moves: Eq. (1)

```text
ΔS_{t_i} = σ · S_{t_i} · ΔW_{t_i}
```

In words: over one day, the price changes by a random percentage. `ΔW` is a random draw from a
normal distribution with mean 0 and variance `Δt` (one day = 1/365 of a year), and `σ` (20%) scales
how big the moves are. This model is called **geometric Brownian motion**. Because there is no
drift term, the price has no built-in tendency to go up or down: on average it stays at S₀ = 1.
That property is called being a *martingale*, and we test it.

**Two ways to simulate it.**

| Scheme | Formula per step | Why |
| --- | --- | --- |
| `euler` | S_{i+1} = S_i · (1 + σ ΔW_i) | Eq. (1) exactly as printed |
| `exact` (default) | S_{i+1} = S_i · exp(σ ΔW_i − σ²Δt/2) | The exact solution of the same process; prices can never go negative, which Section 2.1 requires (S > 0) |

The paper does not say which one it used. With daily steps the two are almost identical: in our
test, run on the same random numbers, they differ by about 0.02% of the price on average. We
default to `exact` because it is the one the authors' public code uses and it guarantees positive
prices.

**Two time grids.** `make_time_grid(30, 365, mode)`:

- `paper` (default): t = 0, 1/365, …, 30/365, i.e. **30 daily hedging steps**, as Section 5 states.
- `authors`: **28 steps**. The authors' code computes the number of time points as
  `int((30/365)/(1/365))`. A computer stores 30/365 and 1/365 slightly imprecisely, the division
  gives 29.999…, and `int()` chops it to 29 points, i.e. 28 steps. This is why the paper's zero-cost
  price, 0.022101, equals the Black–Scholes price for 28 days rather than 30. We use this grid
  **only** when comparing our numbers with the paper's tables.

## 2. What trading costs: Eq. (2)

```text
ΔC_{t_i} = c · S_{t_i} · |Δδ_{t_i}|
```

Every time you change your position by `|Δδ|` shares at price `S`, you pay a fraction `c` of the
traded value. In real markets that fraction covers the bid-ask spread, fees and taxes. The paper
sweeps `c` from 0 up to about 0.67%.

**How we read the paper's timing** (the paper's indexing leaves this open; we follow the reading
that matches Eq. 12 and the authors' code):

- the hedger starts with no shares;
- at each time t_i they choose a position, held until t_{i+1}, using only what is known at t_i;
- the first purchase therefore costs c · S₀ · |position|;
- closing the position at maturity is free, as the paper states below Eq. (5).

Worked example (one of our tests): buy 0.5 shares at S = 1.00, then sell 0.3 at S = 1.10.
Cost = c × (1.00 × 0.5 + 1.10 × 0.3) = 0.83c.

## 3. What the option pays: Examples 2.1 and 2.2

| Option | Payoff | Strike in the paper |
| --- | --- | --- |
| European call | max(S_T − K, 0) | K = 1 (at the money) |
| Lookback call (fixed strike) | max(highest price over the life − K, 0) | K = 1.03 |

The lookback's "highest price" includes the starting price S₀, as the paper writes
max over 0 ≤ t_i ≤ T. Both payoffs are checked against hand-built paths and against pfhedge's
implementation.

## What the tests prove

| Test | Shows |
| --- | --- |
| Martingale (both schemes) | Average final price = 1 within 4 standard errors: no hidden drift |
| Euler increments | Daily % moves have mean 0 and standard deviation σ√Δt, exactly Eq. (1) |
| Exact log-variance | Daily log-returns have variance σ²Δt; all prices positive |
| Euler vs exact | The two schemes agree to under 1% of the price spread |
| Authors' grid | 28 steps, and the final variance equals 28 days, not 30 |
| Cost tests | Hand-worked example, first-trade-only for a constant hedge, zero at c = 0, linear in c |
| Payoff tests | Hand-built paths; lookback includes S₀; match pfhedge |

## What changes for NIFTY (Phase 9)

The same functions are reused unchanged. Only the inputs change: σ is estimated from NIFTY's
history, the grid becomes 21 trading days with Δt = 1/252, and `c` comes from NIFTY's real costs
for each tax period (worked out in Phase 1).
