# Phase 5: Deep hedging (paper Section 3)

**What this phase does:** builds the standard deep hedger of Buehler et al. (2019), the baseline the
paper improves on, and the training loop that teaches any hedger by practice on simulated futures.
Code: `src/ndh/options.py`, `src/ndh/hedgers/`, `src/ndh/train.py`, `scripts/train_one.py`.
Tests: `tests/test_hedgers.py`, `tests/test_train.py`.

## 1. What the network sees: the inputs I_t (Section 5)

Each day t_i, before deciding how many shares to hold, the network receives:

| Input | Meaning | Used for |
| --- | --- | --- |
| log(S_t / K) | where the price is relative to the strike ("log-moneyness") | both options |
| T − t | time left to maturity | both options |
| σ | volatility | both options |
| M_t = max log(S/K) so far | the highest point reached, which sets the lookback's payoff | lookback only |

`OptionSpec` (in `options.py`) builds these inputs, the payoff and the Black–Scholes delta and
gamma for each of the paper's two options.

## 2. The network itself: Eq. (8)

```text
NN = W_L ∘ σ ∘ W_{L−1} ∘ … ∘ σ ∘ W_1
```

A stack of layers. Each `W` mixes its inputs with adjustable weights, and each `σ` (here **ReLU**:
negative values become 0) bends the result, so the network can represent curved relationships.
Section 5: "a four-layer feed-forward neural network with 32 hidden neurons in each layer".

**Assumption:** we read "four-layer" as **four hidden layers of 32 neurons** plus an output layer,
as in the authors' code. That is 3,361 adjustable numbers for the feed-forward hedger. A test
checks this exact shape.

## 3. The feed-forward hedger: Eq. (9)

```text
δ_{t_{i+1}} = NN(I_{t_i}, δ_{t_i})
```

The network gets today's information **and today's holding**, and outputs the next holding.
Following Section 5 (ii), its raw output is squashed by **tanh** into (−1, 1) and **added to the
Black–Scholes delta**:

```text
holding = Black–Scholes delta + tanh(network output)
```

So it starts near the textbook hedge and learns corrections of up to ±1 share.

**Why this is slow to train (the paper's key point).** Each decision feeds into the next, so the 30
days must be computed one after another, and a small change early on ripples through every later
day. The paper calls this **action dependence**. Phase 6's band network removes the previous
holding from the inputs to avoid exactly this.

The tests check that:

- the correction always stays inside ±1 share;
- the previous holding really is an input;
- the decision on day i **never looks at future prices** (we change only the future and confirm
  the earlier decisions don't move);
- every weight receives a learning signal.

## 4. Training: Eq. (10)

```text
θ → θ − η · ∂ρ/∂θ        (the paper uses Adam, a refined version of this step)
```

One **iteration**:

1. Simulate 50,000 fresh 30-day futures (Phase 2).
2. Let the hedger hedge all of them (this phase).
3. Compute the money left in each (Eq. 4, Phase 4).
4. Score them with the loss **E[exp(−λP)]**, the paper's "Loss" in Figures 4 and 6 (Phase 3).
5. Adam nudges all the network's numbers in the direction that lowers the loss. Learning rate
   0.001 and the other settings are Adam's defaults, as Section 5 says.

Repeat for 1,000 iterations (Section 5). The authors' public notebook uses 200, but we follow the
paper.

## 5. Evaluation: Eq. (11)

```text
π(−Z) ≈ ρ(P(−Z, S, δ*))
```

After training, the hedger is frozen and run on **20 fresh batches** of 50,000 futures. Each batch
gives a loss (minus the paper's "utility") and a price ρ = log(loss)/λ. We report the averages and
their spread, which is what Tables B1–B4 list. This matches the authors' code (`evaluate_premium`,
20 runs).

## 6. Running it yourself

```powershell
python scripts/train_one.py --config configs/dev.yaml --cost 0.001
```

This trains the feed-forward hedger at small dev size: 5,000 paths and 50 iterations, about 10
seconds. It prints the first and last loss, the utility and the price, and saves everything to
`runs/`, which Git ignores. The same command with `configs/base.yaml` runs the paper's full size
(about 20 minutes on the laptop for one cost). That is what the Kaggle runs did for all 22 costs (docs/08).

**Don't expect a good result at dev size.** In our check the loss barely moved in 50 short
iterations (1.0252 → 1.0253). That is the slow learning the paper describes for this network, and
the paper itself shows it hasn't converged after 1,000 (Figure 4).

## 7. The paper's 22 costs

`cost_grid()` builds Section 5's costs: 0, then e⁻¹⁰, e⁻⁹·⁷⁵, …, e⁻⁵, which is 4.5×10⁻⁵ to
6.7×10⁻³. A test checks that they match the first column of Tables B1–B4.
