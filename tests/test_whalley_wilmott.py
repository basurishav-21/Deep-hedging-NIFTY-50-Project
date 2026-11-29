"""Phase 7 tests: the Whalley-Wilmott band (Remark 4.2, Eq. 20) and the Section 4.2 diagnostics."""

import math

import pytest
import torch

from ndh.diagnostics import band_vs_log_moneyness, response_curve
from ndh.hedgers import (
    FeedForwardHedger,
    NoTransactionBandHedger,
    WhalleyWilmottHedger,
    clamp,
    whalley_wilmott_half_width,
)
from ndh.market import make_time_grid, simulate_gbm
from ndh.options import OptionSpec
from ndh.pnl import terminal_wealth
from ndh.risk import expected_exponential_loss

GRID = make_time_grid(30)
SIGMA = 0.2
EURO = OptionSpec("european", 1.0)
LOOK = OptionSpec("lookback", 1.03)
ONE = torch.tensor(1.0)


def prices(n=2000, seed=0, grid=GRID):
    return simulate_gbm(n, SIGMA, grid, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- Eq. (20)


def test_half_width_hand_worked():
    """c = 0.001, S = 1, Gamma = 10, lambda = 1: (3 * 0.001 * 1 * 100 / 2)^(1/3) = 0.15^(1/3)."""
    w = whalley_wilmott_half_width(ONE, torch.tensor(10.0), 1e-3, 1.0)
    assert w.item() == pytest.approx(0.15 ** (1 / 3))


def test_half_width_scales_as_cube_roots():
    g = torch.tensor(7.0)
    base = whalley_wilmott_half_width(ONE, g, 1e-4, 1.0)
    assert whalley_wilmott_half_width(ONE, g, 8e-4, 1.0).item() == pytest.approx(2 * base.item())
    assert whalley_wilmott_half_width(ONE, g, 1e-4, 8.0).item() == pytest.approx(base.item() / 2)
    assert whalley_wilmott_half_width(ONE, 2 * g, 1e-4, 1.0).item() == pytest.approx(
        2 ** (2 / 3) * base.item()
    )


def test_half_width_matches_pfhedge():
    F = pytest.importorskip("pfhedge.nn.functional")
    s, g = torch.tensor([0.95, 1.0, 1.1]), torch.tensor([3.0, 14.0, 6.0])
    assert torch.allclose(
        whalley_wilmott_half_width(s, g, 5e-4, 1.0), F.ww_width(gamma=g, spot=s, cost=5e-4, a=1.0)
    )


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_zero_cost_is_the_delta_hedge(option):
    s = prices()
    assert torch.allclose(
        WhalleyWilmottHedger(option, 0.0)(s, GRID, SIGMA), option.delta(s, GRID, SIGMA)
    )


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_band_centred_on_delta_and_holdings_follow_clamp(option):
    hedger = WhalleyWilmottHedger(option, 1e-3)
    s = prices()
    lower, upper = hedger.bands(s, GRID, SIGMA)
    delta = option.delta(s, GRID, SIGMA)
    assert torch.allclose((lower + upper) / 2, delta, atol=1e-6)
    assert torch.all(upper >= lower)
    h = hedger(s, GRID, SIGMA)
    previous = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
    assert torch.allclose(h, clamp(previous, lower, upper))


def test_has_no_trainable_parameters():
    assert sum(p.numel() for p in WhalleyWilmottHedger(EURO, 1e-3).parameters()) == 0


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_band_beats_plain_delta_hedging_when_trading_costs(option):
    c = 1.5e-3
    s = prices(20_000, seed=1)
    z = option.payoff(s)
    ww = terminal_wealth(z, s, WhalleyWilmottHedger(option, c)(s, GRID, SIGMA), c)
    delta = terminal_wealth(z, s, option.delta(s, GRID, SIGMA), c)
    assert expected_exponential_loss(ww) < expected_exponential_loss(delta)


@pytest.mark.parametrize(
    "cost,paper_loss",
    [(0.0, 1.022347), (math.exp(-10), 1.022410), (math.exp(-9), 1.022460)],
)
def test_reproduces_table_b1_asymptotic_column_at_small_cost(cost, paper_loss):
    """Table B1, "Asymptotic" column, on the authors' 28-step grid: the paper's error bars are
    about +-0.00001; we allow 4e-5 for Monte Carlo noise in 10 batches of 50,000 paths."""
    grid = make_time_grid(30, 365, "authors")
    losses = []
    for seed in range(10):
        s = prices(50_000, seed, grid)
        h = WhalleyWilmottHedger(EURO, cost)(s, grid, SIGMA)
        losses.append(expected_exponential_loss(terminal_wealth(EURO.payoff(s), s, h, cost)).item())
    assert sum(losses) / len(losses) == pytest.approx(paper_loss, abs=4e-5)


# ---------------------------------------------------------------- diagnostics (Section 4.2)

HOLDINGS = torch.linspace(-0.5, 1.5, 81)


def test_response_curve_of_a_band_is_flat_then_diagonal_then_flat():
    hedger = WhalleyWilmottHedger(EURO, 2e-3)
    nxt = response_curve(hedger, GRID, SIGMA, 0.0, 15, HOLDINGS)
    lo, hi = nxt.min(), nxt.max()
    inside = (HOLDINGS >= lo) & (HOLDINGS <= hi)
    assert torch.allclose(nxt[inside], HOLDINGS[inside])  # no trade inside the band
    assert torch.all(nxt[HOLDINGS < lo] == lo) and torch.all(nxt[HOLDINGS > hi] == hi)
    assert hi - lo > 0.05


def test_response_curve_works_for_every_hedger():
    torch.manual_seed(0)
    for hedger in [FeedForwardHedger(EURO), NoTransactionBandHedger(EURO), FeedForwardHedger(LOOK)]:
        nxt = response_curve(hedger, GRID, SIGMA, 0.02, 10, HOLDINGS)
        assert nxt.shape == HOLDINGS.shape and torch.isfinite(nxt).all()


def test_band_across_moneyness_contains_delta():
    lm = torch.linspace(-0.1, 0.1, 41)  # the x-axis of Figure 3
    lower, upper, delta = band_vs_log_moneyness(
        WhalleyWilmottHedger(EURO, 4.5e-5), GRID, SIGMA, lm, 15
    )
    assert torch.all(lower <= delta) and torch.all(delta <= upper)
    assert torch.all(torch.diff(delta) > 0)  # delta rises with the price
