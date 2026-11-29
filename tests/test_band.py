"""Phase 6 tests: the no-transaction band network (paper Section 4.1, Eqs. 12-13, Section 5 (i))."""

import pytest
import torch

from ndh.hedgers import FeedForwardHedger, NoTransactionBandHedger, clamp
from ndh.market import make_time_grid, simulate_gbm
from ndh.options import OptionSpec
from ndh.train import MarketSetup, evaluate, train
from ndh.utils import set_seed

GRID = make_time_grid(30)
SIGMA = 0.2
EURO = OptionSpec("european", 1.0)
LOOK = OptionSpec("lookback", 1.03)


def prices(n=64, seed=0):
    return simulate_gbm(n, SIGMA, GRID, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- Eq. (13)


def test_clamp_three_cases():
    x = torch.tensor([-0.2, 0.5, 1.4])
    lo, hi = torch.tensor(0.0), torch.tensor(1.0)
    assert torch.equal(clamp(x, lo, hi), torch.tensor([0.0, 0.5, 1.0]))


def test_clamp_inverted_band_gives_midpoint():
    """Section 4.1: if b_l > b_u, clamp := (b_l + b_u) / 2."""
    out = clamp(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.0]))
    assert torch.equal(out, torch.tensor([0.0, 0.5]))  # same as the authors' docstring example


def test_clamp_slope_changes_gradients_but_not_values():
    x = torch.tensor([-0.5, 0.5, 2.0], requires_grad=True)
    lo, hi = torch.tensor(0.0), torch.tensor(1.0)
    plain = clamp(x, lo, hi)
    (g_plain,) = torch.autograd.grad(plain.sum(), x)
    sloped = clamp(x, lo, hi, slope=0.01)
    (g_sloped,) = torch.autograd.grad(sloped.sum(), x)
    assert torch.equal(plain, sloped)
    assert torch.equal(g_plain, torch.tensor([0.0, 1.0, 0.0]))  # gradient vanishes when clamped
    assert torch.allclose(g_sloped, torch.tensor([0.01, 1.0, 0.01]))


# ---------------------------------------------------------------- Eq. (12), Section 5 (i)


def test_band_network_does_not_take_the_holding_as_input():
    """The key design choice: NN(I_t), not NN(I_t, delta_t) as in Eq. (9)."""
    assert NoTransactionBandHedger(EURO).mlp[0].in_features == EURO.n_features
    assert NoTransactionBandHedger(EURO).mlp[-1].out_features == 2


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_band_is_built_around_black_scholes_delta(option):
    """b_l = delta - LeakyReLU(out_1), b_u = delta + LeakyReLU(out_2)."""
    torch.manual_seed(0)
    hedger = NoTransactionBandHedger(option)
    s = prices()
    lower, upper = hedger.bands(s, GRID, SIGMA)
    feats = option.features(s, GRID, SIGMA)
    raw = torch.nn.functional.leaky_relu(hedger.mlp(feats), 0.01)
    delta = option.delta(s, GRID, SIGMA)
    assert torch.allclose(lower, delta - raw[..., 0])
    assert torch.allclose(upper, delta + raw[..., 1])


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_holdings_follow_the_clamp_rule(option):
    """Every day: no trade inside the band, otherwise move to the nearest edge."""
    torch.manual_seed(0)
    hedger = NoTransactionBandHedger(option)
    s = prices()
    with torch.no_grad():
        h = hedger(s, GRID, SIGMA)
        lower, upper = hedger.bands(s, GRID, SIGMA)
    previous = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
    assert torch.allclose(h, clamp(previous, lower, upper))
    inside = (previous >= lower) & (previous <= upper)
    assert torch.equal(h[inside], previous[inside])  # inside the band: no transaction


def test_batched_bands_equal_step_by_step():
    """All steps go through the network at once; check it equals computing them one by one."""
    torch.manual_seed(0)
    hedger = NoTransactionBandHedger(EURO)
    s = prices()
    lower, _ = hedger.bands(s, GRID, SIGMA)
    feats = EURO.features(s, GRID, SIGMA)
    delta = EURO.delta(s, GRID, SIGMA)
    for i in [0, 7, 29]:
        one = delta[:, i] - torch.nn.functional.leaky_relu(hedger.mlp(feats[:, i]), 0.01)[:, 0]
        assert torch.allclose(lower[:, i], one, atol=1e-6)


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_band_network_is_causal(option):
    torch.manual_seed(0)
    hedger = NoTransactionBandHedger(option)
    s = prices()
    i = 12
    shocked = s.clone()
    shocked[:, i + 1 :] *= 1.3
    with torch.no_grad():
        a, b = hedger(s, GRID, SIGMA), hedger(shocked, GRID, SIGMA)
    assert torch.allclose(a[:, : i + 1], b[:, : i + 1])


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    hedger = NoTransactionBandHedger(EURO)
    hedger(prices(), GRID, SIGMA).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in hedger.parameters())


# ---------------------------------------------------------------- the paper's claim, in small


@pytest.mark.parametrize("cost", [5.5e-4, 6.7e-3])  # the "small" and "large" costs of Fig. 4
def test_band_network_beats_feedforward_after_short_training(cost):
    """Section 5's claim at laptop scale: after the same 60 iterations on 5,000 paths, the band
    network reaches a lower loss on held-out paths. (Our check: 12 of 12 cases across both
    options, both costs and three seeds; the full test is Phase 8.)"""
    setup = MarketSetup(EURO, GRID, SIGMA, cost)
    losses = []
    for hedger_class in [FeedForwardHedger, NoTransactionBandHedger]:
        set_seed(0)
        hedger = hedger_class(EURO)
        train(hedger, setup, 5000, 60, generator=torch.Generator().manual_seed(0))
        losses.append(evaluate(hedger, setup, 20000, 4, torch.Generator().manual_seed(99)).loss)
    feedforward, band = losses
    assert band < feedforward
