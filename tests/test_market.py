"""Phase 2 tests: paper Section 2.1 (Eq. 1, Eq. 2, Examples 2.1 and 2.2)."""

import math

import pytest
import torch

from ndh.market import (
    cost_increments,
    european_call_payoff,
    lookback_call_payoff,
    make_time_grid,
    simulate_gbm,
    total_cost,
)

SIGMA = 0.2
N = 200_000


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- time grid


def test_paper_grid_has_30_steps():
    grid = make_time_grid(30, 365, "paper")
    assert grid.n_steps == 30
    assert grid.times[-1].item() == pytest.approx(30 / 365)
    assert grid.time_to_maturity[0].item() == pytest.approx(30 / 365)
    assert grid.time_to_maturity[-1].item() == pytest.approx(0.0, abs=1e-12)


def test_authors_grid_reproduces_the_rounding_to_28_steps():
    assert (30 / 365) / (1 / 365) < 30  # the floating-point root cause
    grid = make_time_grid(30, 365, "authors")
    assert grid.n_steps == 28
    assert grid.maturity == pytest.approx(30 / 365)
    # their network sees time to maturity 30/365 down to 3/365 on its 28 decision steps
    assert grid.time_to_maturity[0].item() == pytest.approx(30 / 365)
    assert grid.time_to_maturity[grid.n_steps - 1].item() == pytest.approx(3 / 365)


def test_unknown_grid_mode_raises():
    with pytest.raises(ValueError):
        make_time_grid(30, 365, "weekly")


# ---------------------------------------------------------------- Eq. (1)


@pytest.mark.parametrize("scheme", ["exact", "euler"])
def test_gbm_shape_and_start(scheme):
    grid = make_time_grid(30)
    s = simulate_gbm(10, SIGMA, grid, scheme=scheme, generator=gen())
    assert s.shape == (10, 31)
    assert torch.all(s[:, 0] == 1.0)


@pytest.mark.parametrize("scheme", ["exact", "euler"])
def test_gbm_is_a_martingale(scheme):
    """Zero drift (Eq. 1): E[S_T] = S_0, checked within 4 standard errors."""
    grid = make_time_grid(30)
    s = simulate_gbm(N, SIGMA, grid, scheme=scheme, generator=gen(1), dtype=torch.float64)
    st = s[:, -1]
    se = st.std() / math.sqrt(N)
    assert abs(st.mean().item() - 1.0) < 4 * se.item()


def test_euler_increments_follow_eq1_exactly():
    """Literal Eq. (1): Delta S / S = sigma * Delta W, so it has mean 0 and std sigma sqrt(dt)."""
    grid = make_time_grid(30)
    s = simulate_gbm(N, SIGMA, grid, scheme="euler", generator=gen(2), dtype=torch.float64)
    rel = (s[:, 1:] - s[:, :-1]) / s[:, :-1]
    assert rel.mean().item() == pytest.approx(0.0, abs=2e-4)
    assert rel.std().item() == pytest.approx(SIGMA * math.sqrt(grid.dt), rel=5e-3)


def test_exact_scheme_log_return_variance():
    grid = make_time_grid(30)
    s = simulate_gbm(N, SIGMA, grid, scheme="exact", generator=gen(3), dtype=torch.float64)
    log_ret = torch.diff(s.log(), dim=1)
    assert log_ret.var().item() == pytest.approx(SIGMA**2 * grid.dt, rel=5e-3)
    assert torch.all(s > 0)


def test_euler_and_exact_agree_at_maturity():
    grid = make_time_grid(30)
    a = simulate_gbm(N, SIGMA, grid, scheme="exact", generator=gen(4), dtype=torch.float64)
    b = simulate_gbm(N, SIGMA, grid, scheme="euler", generator=gen(4), dtype=torch.float64)
    assert a[:, -1].std().item() == pytest.approx(b[:, -1].std().item(), rel=1e-2)
    # With the same random numbers the schemes differ only by O(sigma^2 dt) per step:
    # tiny on average, a few thousandths at most even in the extreme tail of 200,000 paths.
    gap = (a - b).abs()
    assert gap.mean().item() < 5e-4  # under 1% of the terminal price spread (std about 0.057)
    assert gap.max().item() < 1e-2


def test_authors_grid_terminal_variance_is_28_days():
    grid = make_time_grid(30, 365, "authors")
    s = simulate_gbm(N, SIGMA, grid, generator=gen(5), dtype=torch.float64)
    days = s[:, -1].log().var().item() / (SIGMA**2 * grid.dt)
    assert days == pytest.approx(28, rel=1e-2)


def test_seeded_generator_is_reproducible():
    grid = make_time_grid(30)
    assert torch.equal(
        simulate_gbm(5, SIGMA, grid, generator=gen(7)),
        simulate_gbm(5, SIGMA, grid, generator=gen(7)),
    )


# ---------------------------------------------------------------- Eq. (2)

PRICES = torch.tensor([[1.0, 1.1, 0.9]])


def test_cost_hand_worked_example():
    """Buy 0.5 at S=1.0, then sell 0.3 at S=1.1: C_T = c (1.0*0.5 + 1.1*0.3) = 0.83 c."""
    hedge = torch.tensor([[0.5, 0.2]])
    c = 0.01
    inc = cost_increments(PRICES, hedge, c)
    assert torch.allclose(inc, torch.tensor([[0.005, 0.0033]]))
    assert total_cost(PRICES, hedge, c).item() == pytest.approx(0.0083)


def test_constant_hedge_pays_only_the_first_trade():
    hedge = torch.full((1, 2), 0.7)
    assert total_cost(PRICES, hedge, 0.01).item() == pytest.approx(0.01 * 1.0 * 0.7)


def test_cost_is_zero_without_cost_and_linear_in_c():
    hedge = torch.tensor([[0.5, -0.4]])
    assert total_cost(PRICES, hedge, 0.0).item() == 0.0
    assert total_cost(PRICES, hedge, 0.02).item() == pytest.approx(
        2 * total_cost(PRICES, hedge, 0.01).item()
    )


def test_cost_rejects_bad_inputs():
    with pytest.raises(ValueError):
        cost_increments(PRICES, torch.zeros(1, 2), 1.0)
    with pytest.raises(ValueError):
        cost_increments(PRICES, torch.zeros(1, 3), 0.01)


# ---------------------------------------------------------------- Examples 2.1, 2.2


def test_european_payoff():
    s = torch.tensor([[1.0, 1.2, 1.1], [1.0, 0.9, 0.95]])
    assert torch.allclose(european_call_payoff(s, 1.0), torch.tensor([0.1, 0.0]))


def test_lookback_payoff_uses_running_max_including_s0():
    s = torch.tensor([[1.05, 1.0, 0.98], [1.0, 1.08, 1.01], [1.0, 1.01, 1.02]])
    assert torch.allclose(lookback_call_payoff(s, 1.03), torch.tensor([0.02, 0.05, 0.0]))


def test_payoffs_match_pfhedge_reference():
    F = pytest.importorskip("pfhedge.nn.functional")
    grid = make_time_grid(30)
    s = simulate_gbm(1000, SIGMA, grid, generator=gen(8))
    assert torch.allclose(european_call_payoff(s, 1.0), F.european_payoff(s, strike=1.0))
    assert torch.allclose(lookback_call_payoff(s, 1.03), F.lookback_payoff(s, strike=1.03))


def test_driftfree_authors_grid_removes_exactly_the_notebook_drift():
    """docs/08 section 6.1: same draws, same 28 steps; only the drift term differs."""
    import math

    import torch

    from ndh.market import make_time_grid, simulate_gbm

    sigma = 0.2
    paths = {}
    for mode in ["authors", "authors_driftfree"]:
        grid = make_time_grid(30, 365, mode)
        assert grid.n_steps == 28
        gen = torch.Generator().manual_seed(7)
        paths[mode] = simulate_gbm(1000, sigma, grid, generator=gen, dtype=torch.float64)
    ratio = paths["authors"][:, -1] / paths["authors_driftfree"][:, -1]
    expected = math.exp(-0.5 * sigma**2 * (30 - 28) / 365)  # = 0.99989
    assert torch.allclose(ratio, torch.full_like(ratio, expected), rtol=0, atol=1e-12)
    assert torch.equal(
        make_time_grid(30, 365, "authors").time_to_maturity,
        make_time_grid(30, 365, "authors_driftfree").time_to_maturity,
    )
