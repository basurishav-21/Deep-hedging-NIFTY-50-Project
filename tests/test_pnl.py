"""Phase 4 tests: paper Section 2.3 (Eqs. 4-7, Proposition 2.8, Proposition 2.10, Remark 2.11)."""

import pytest
import torch

from ndh.greeks import european_call_price
from ndh.market import (
    european_call_payoff,
    lookback_call_payoff,
    make_time_grid,
    simulate_gbm,
)
from ndh.pnl import (
    european_delta_hedge,
    hedge_gains,
    indifference_price,
    lookback_delta_hedge,
    optimal_risk_scaled_hedge,
    terminal_wealth,
)
from ndh.risk import entropic_risk

D = torch.float64
SIGMA = 0.2
PRICES = torch.tensor([[1.0, 1.1, 0.9]], dtype=D)
HEDGE = torch.tensor([[0.5, 0.2]], dtype=D)


def paths(n=50_000, mode="paper", seed=0):
    grid = make_time_grid(30, 365, mode)
    return grid, simulate_gbm(
        n, SIGMA, grid, generator=torch.Generator().manual_seed(seed), dtype=D
    )


# ---------------------------------------------------------------- Eqs. (4) and (5)


def test_hedge_gains_hand_worked():
    """Eq. (5): 0.5 * (1.1 - 1.0) + 0.2 * (0.9 - 1.1) = 0.05 - 0.04 = 0.01."""
    assert hedge_gains(PRICES, HEDGE).item() == pytest.approx(0.01)


def test_terminal_wealth_hand_worked():
    """Eq. (4): -Z + gains - cost = -0.05 + 0.01 - 0.0083 (cost from the Phase 2 example)."""
    z = torch.tensor([0.05], dtype=D)
    assert terminal_wealth(z, PRICES, HEDGE, 0.01).item() == pytest.approx(-0.0483)


def test_no_hedge_no_cost_leaves_only_the_liability():
    grid, s = paths(1000)
    z = european_call_payoff(s)
    assert torch.allclose(terminal_wealth(z, s, torch.zeros(1000, grid.n_steps, dtype=D), 0.01), -z)


def test_terminal_wealth_matches_pfhedge():
    F = pytest.importorskip("pfhedge.nn.functional")
    grid, s = paths(2000)
    h = european_delta_hedge(s, grid, SIGMA)
    z = european_call_payoff(s)
    # pfhedge stores one hedge per time point; the last one is never traded, so repeat ours
    unit = torch.cat([h, h[:, -1:]], dim=1)
    ref = F.pl(s.unsqueeze(1), unit.unsqueeze(1), cost=[0.003], payoff=z)
    assert torch.allclose(terminal_wealth(z, s, h, 0.003), ref)


# ---------------------------------------------------------------- Prop. 2.10, Remark 2.11


def test_delta_hedge_price_reproduces_the_paper_on_the_authors_grid():
    """c = 0, delta hedge, authors' 28-step grid: Table B2 reports 0.022101 +- 0.000004."""
    grid, s = paths(200_000, mode="authors", seed=1)
    wealth = terminal_wealth(european_call_payoff(s), s, european_delta_hedge(s, grid, SIGMA), 0.0)
    price = indifference_price(entropic_risk(wealth).item(), 0.0)
    assert price == pytest.approx(0.022101, abs=3e-5)


def test_delta_hedge_price_is_black_scholes_on_the_paper_grid():
    """Prop. 2.10: with no cost, delta hedging replicates the option, so the indifference price
    is (close to) the Black-Scholes price. 30 daily steps: 0.022872."""
    grid, s = paths(200_000, seed=2)
    wealth = terminal_wealth(european_call_payoff(s), s, european_delta_hedge(s, grid, SIGMA), 0.0)
    bs = european_call_price(torch.tensor(1.0, dtype=D), torch.tensor(30 / 365, dtype=D), SIGMA)
    assert entropic_risk(wealth).item() == pytest.approx(bs.item(), abs=3e-5)


def test_hedging_removes_most_of_the_risk():
    grid, s = paths(50_000, seed=3)
    for z, h in [
        (european_call_payoff(s), european_delta_hedge(s, grid, SIGMA)),
        (lookback_call_payoff(s), lookback_delta_hedge(s, grid, SIGMA)),
    ]:
        naked = terminal_wealth(z, s, torch.zeros_like(h), 0.0)
        hedged = terminal_wealth(z, s, h, 0.0)
        assert hedged.std() < 0.3 * naked.std()


# ---------------------------------------------------------------- Eq. (6), Prop. 2.8, Eq. (7)


def test_no_liability_means_no_trading_and_zero_risk():
    """pi(0) = 0 in the driftless market: with costs, the best scaled hedge is no hedge."""
    grid, s = paths(50_000, seed=4)
    base = european_delta_hedge(s, grid, SIGMA)
    risk, h = optimal_risk_scaled_hedge(torch.zeros(len(s), dtype=D), s, base, cost=1e-3)
    assert risk == pytest.approx(0.0, abs=1e-6)
    assert abs(h) < 1e-3


@pytest.fixture(scope="module")
def setup():
    grid, s = paths(20_000, seed=5)
    base = european_delta_hedge(s, grid, SIGMA)
    return s, base, -european_call_payoff(s), -lookback_call_payoff(s)


def pi(x, s, base, cost=1e-3):
    return optimal_risk_scaled_hedge(x, s, base, cost)[0]


def test_prop_2_8_i_non_increasing(setup):
    s, base, x1, _ = setup
    x2 = x1 + 0.01 * torch.rand(x1.shape, generator=torch.Generator().manual_seed(0), dtype=D)
    assert pi(x1, s, base) >= pi(x2, s, base)


def test_prop_2_8_ii_convex(setup):
    s, base, x1, x2 = setup
    for a in [0.25, 0.5, 0.75]:
        assert (
            pi(a * x1 + (1 - a) * x2, s, base)
            <= a * pi(x1, s, base) + (1 - a) * pi(x2, s, base) + 1e-9
        )


@pytest.mark.parametrize("eta", [-0.02, 0.005, 0.1])
def test_prop_2_8_iii_cash_equivalent(setup, eta):
    s, base, x1, _ = setup
    assert pi(x1 + eta, s, base) == pytest.approx(pi(x1, s, base) - eta, abs=1e-9)


def test_eq7_price_with_costs_exceeds_price_without(setup):
    """Trading costs make hedging dearer, so the indifference price rises with c."""
    s, base, x1, _ = setup
    zero = torch.zeros_like(x1)
    p0 = indifference_price(pi(x1, s, base, 0.0), pi(zero, s, base, 0.0))
    p1 = indifference_price(pi(x1, s, base, 1e-3), pi(zero, s, base, 1e-3))
    assert p1 > p0
