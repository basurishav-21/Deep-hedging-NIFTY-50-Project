# Phase 6: The no-transaction band network (paper Section 4.1)

**What this phase does:** builds the paper's own contribution. Code:
`src/ndh/hedgers/band_network.py`. Tests: `tests/test_band.py`.

## 1. The idea: a band instead of a target

The feed-forward hedger (Phase 5) answers "how many shares should I hold tomorrow?" directly. The
band network answers a different question: **"what range of holdings is acceptable?"**

```text
(b_l, b_u) = NN(I_t)                         Eq. (12)
δ_{t+1}   = clamp(δ_t, b_l, b_u)             Eqs. (12)-(13)
```

- If today's holding is **inside** the band [b_l, b_u], **don't trade**.
- If it's **below** the band, buy just enough to reach b_l.
- If it's **above** the band, sell just enough to reach b_u.

**Why this makes sense.** If the price moves a little, the ideal holding moves a little. But the
price may move back tomorrow, and you'd have paid fees twice for nothing. So small deviations are
tolerated, and only big ones are corrected. With costs, this was proven optimal for European
options by Davis, Panas & Zariphopoulou (1993). The paper's Proposition 4.1 (Phase 7) extends the
proof to other options and utilities.

**Why it learns faster.** The network's inputs are only today's market information I_t, **not**
today's holding. So the decisions no longer feed into each other inside the network: the "action
dependence" of Phase 5 is gone. A bonus: since the band for every day can be computed at once, all
30 days go through the network in a single batch, and only the cheap clamp runs day by day. A test
checks this gives exactly the same bands as computing them one day at a time.

## 2. How the band is built (Section 5 (i))

The network has two outputs. Each passes through **LeakyReLU** (negative values shrunk to 1%), then:

```text
b_l = Black–Scholes delta − LeakyReLU(output₁)
b_u = Black–Scholes delta + LeakyReLU(output₂)
```

So the band sits around the textbook delta, and the network learns how wide it should be above
and below. Positive outputs give a band that contains delta. Small negative outputs can make it
slightly offset or even upside down, which the next rule handles.

## 3. The clamp, with the paper's two tips (Section 4.1)

| Tip | What the paper says | What we do |
| --- | --- | --- |
| Upside-down band | If b_l > b_u, use the midpoint (b_l + b_u)/2 | Implemented exactly; our test reproduces the authors' own example |
| Small slope | Inside the clamped regions the learning signal is zero; "a small slope may help" | **Off by default**, because the authors' code doesn't use it. Switch it on with `model.clamp_slope` in the config. It changes only the learning signal, never the holdings, so the strategy is still exactly a band strategy. A test confirms this. |

## 4. What the tests prove

- Clamp: the three cases, the upside-down rule, and that the slope changes gradients but not values.
- The network's input really excludes the holding, and it outputs two numbers.
- The bands equal delta ∓ LeakyReLU(outputs), for both options.
- Every holding obeys the rule: no trade inside the band, move to the edge otherwise.
- Bands computed all at once equal bands computed day by day.
- No peeking at future prices, and every weight gets a learning signal.
- **A first look at the paper's main claim.** After the same short training (60 iterations, 5,000
  paths), the band network reaches a lower loss than the feed-forward network on held-out futures.

## 5. Early evidence

Before writing the tests, we ran both networks at laptop scale: 60 iterations on 5,000 paths each,
evaluated on 20,000 held-out paths. That covered both options, the paper's "small" and "large"
costs, and three seeds. **The band network won in 12 of 12 cases.** The gap is largest at the high
cost, as the paper's Figure 4b suggests:

| Option, cost | Feed-forward loss | Band network loss |
| --- | --- | --- |
| European, c = 5.5×10⁻⁴ | 1.02431 | 1.02349–1.02363 |
| European, c = 6.7×10⁻³ | 1.0349–1.0353 | 1.0248–1.0254 |
| Lookback, c = 5.5×10⁻⁴ | 1.02136–1.02138 | 1.01986–1.02034 |
| Lookback, c = 6.7×10⁻³ | 1.0394–1.0403 | 1.0199–1.0260 |

Lower is better. This is not the replication (that's Phase 8, at full size on Kaggle), but it's
an encouraging sign.

## 6. Try it

```powershell
python scripts/train_one.py --config configs/dev.yaml --cost 0.001 --method band
```

Compare with `--method feedforward` from Phase 5. In our run at c = 0.001, the band network's loss
fell from 1.0254 to 1.0240 in 50 iterations, while the feed-forward network's barely moved.
