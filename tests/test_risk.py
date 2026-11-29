"""Phase 3 tests: paper Section 2.2 (Definitions 2.3-2.4, Eq. 3, Proposition 2.5, Example 2.6)."""

import math

import numpy as np
import pytest
import torch

from ndh.risk import (
    entropic_risk,
    expected_exponential_loss,
    exponential_utility,
    loss_to_entropic,
    normalised_exponential_utility,
    optimized_certainty_equivalent,
)

RNG = np.random.default_rng(0)
LAMBDAS = [0.5, 1.0, 3.0]


def samples(n: int = 5000, scale: float = 0.05, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # skewed, option-like outcomes: a normal part minus a call-like payoff
    z = torch.randn(n, generator=g, dtype=torch.float64)
    return scale * z - torch.clamp(scale * torch.randn(n, generator=g, dtype=torch.float64), min=0)


def rho(x: torch.Tensor, lam: float) -> float:
    return entropic_risk(x, lam).item()


# ------------------------------------------------------------ Definition 2.3


@pytest.mark.parametrize("u", [exponential_utility, normalised_exponential_utility])
def test_exponential_utility_is_a_utility(u):
    """Definition 2.3: non-decreasing and concave."""
    x = np.linspace(-3, 3, 601)
    y = u(x, 1.0)
    assert np.all(np.diff(y) >= 0)  # (i) non-decreasing
    assert np.all(np.diff(y, 2) <= 1e-12)  # (ii) concave: second differences <= 0


def test_normalised_utility_has_u0_0_and_slope_1():
    assert normalised_exponential_utility(np.array(0.0), 2.0) == pytest.approx(0.0)
    h = 1e-6
    slope = (normalised_exponential_utility(np.array(h), 2.0) - 0.0) / h
    assert slope == pytest.approx(1.0, rel=1e-5)


# ------------------------------------------------------------ Eq. (3) vs Example 2.6


@pytest.mark.parametrize("lam", LAMBDAS)
def test_oce_of_normalised_utility_equals_entropic_risk(lam):
    """Example 2.6: with u normalised (u(0)=0, u'(0)=1), Eq. (3) IS the entropic risk measure."""
    x = samples()
    oce = optimized_certainty_equivalent(x, lambda v: normalised_exponential_utility(v, lam))
    assert oce == pytest.approx(rho(x, lam), abs=1e-8)


@pytest.mark.parametrize("lam", LAMBDAS)
def test_oce_of_papers_literal_utility_is_shifted_by_a_constant(lam):
    """With u = -exp(-lambda x) as printed, Eq. (3) = entropic + (1 + log lambda) / lambda.

    The shift does not depend on X, so it cancels in prices (Eq. 7) and leaves the optimal
    hedge unchanged. See docs/03-risk.md.
    """
    x = samples()
    oce = optimized_certainty_equivalent(x, lambda v: exponential_utility(v, lam))
    shift = (1.0 + math.log(lam)) / lam
    assert oce == pytest.approx(rho(x, lam) + shift, abs=1e-8)


# ------------------------------------------------------------ Proposition 2.5


@pytest.mark.parametrize("lam", LAMBDAS)
def test_prop_2_5_i_non_increasing(lam):
    """X1 <= X2 in every outcome  =>  rho(X1) >= rho(X2)."""
    for seed in range(20):
        x1 = samples(seed=seed)
        x2 = x1 + torch.rand(x1.shape, dtype=torch.float64) * 0.1  # never less than x1
        assert rho(x1, lam) >= rho(x2, lam)


@pytest.mark.parametrize("lam", LAMBDAS)
def test_prop_2_5_ii_convex(lam):
    """rho(a X1 + (1 - a) X2) <= a rho(X1) + (1 - a) rho(X2)."""
    for seed in range(20):
        x1, x2 = samples(seed=seed), samples(seed=seed + 100, scale=0.1)
        for a in np.linspace(0, 1, 11):
            mix = rho(a * x1 + (1 - a) * x2, lam)
            assert mix <= a * rho(x1, lam) + (1 - a) * rho(x2, lam) + 1e-12


@pytest.mark.parametrize("lam", LAMBDAS)
@pytest.mark.parametrize("eta", [-0.3, 0.0, 0.01, 2.5])
def test_prop_2_5_iii_cash_equivalent(lam, eta):
    """rho(X + eta) = rho(X) - eta."""
    x = samples()
    assert rho(x + eta, lam) == pytest.approx(rho(x, lam) - eta, abs=1e-12)


def test_prop_2_5_holds_for_the_general_oce_too():
    """The same three properties, on the general Eq. (3) implementation."""
    u = normalised_exponential_utility
    x1 = samples(1000)
    x2 = x1 + 0.02
    assert optimized_certainty_equivalent(x1, u) >= optimized_certainty_equivalent(x2, u)
    y = samples(1000, seed=5)
    mix = optimized_certainty_equivalent(0.5 * x1 + 0.5 * y, u)
    assert (
        mix
        <= 0.5 * optimized_certainty_equivalent(x1, u)
        + 0.5 * (optimized_certainty_equivalent(y, u))
        + 1e-9
    )
    assert optimized_certainty_equivalent(x1 + 0.7, u) == pytest.approx(
        optimized_certainty_equivalent(x1, u) - 0.7, abs=1e-8
    )


# ------------------------------------------------------------ entropic risk: behaviour


def test_entropic_risk_of_a_sure_amount_is_minus_that_amount():
    assert rho(torch.full((10,), 0.3, dtype=torch.float64), 1.0) == pytest.approx(-0.3)


def test_entropic_risk_is_at_least_the_expected_loss():
    """Jensen: rho(X) >= -E[X]; risk aversion makes uncertainty cost something."""
    x = samples()
    assert rho(x, 1.0) >= -x.mean().item()


def test_entropic_risk_does_not_overflow_on_huge_losses():
    x = torch.tensor([-1000.0, -999.0, 0.0], dtype=torch.float64)
    value = rho(x, 1.0)
    assert math.isfinite(value)
    assert value == pytest.approx(1000.0 + math.log((1 + math.exp(-1)) / 3), rel=1e-12)


def test_entropic_risk_is_differentiable():
    x = samples(100).requires_grad_()
    entropic_risk(x).backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad.sum().item() == pytest.approx(-1.0)  # cash equivalence, as a derivative


def test_loss_and_table_conversion():
    """Table B1's -1.022347 at c = 0 corresponds to a price of 0.022101 in Table B2."""
    assert loss_to_entropic(1.022347) == pytest.approx(0.022101, abs=1e-6)
    x = samples()
    assert loss_to_entropic(expected_exponential_loss(x).item()) == pytest.approx(rho(x, 1.0))


def test_lambda_must_be_positive():
    with pytest.raises(ValueError):
        entropic_risk(samples(), 0.0)


def test_matches_pfhedge_reference():
    F = pytest.importorskip("pfhedge.nn.functional")
    x = samples()
    for lam in LAMBDAS:
        assert entropic_risk(x, lam).item() == pytest.approx(
            F.entropic_risk_measure(x, a=lam).item(), abs=1e-12
        )
    assert torch.allclose(exponential_utility(x, 2.0), F.exp_utility(x, a=2.0))
