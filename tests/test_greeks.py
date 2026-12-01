"""Phase 4 tests: Black-Scholes greeks for the European and lookback calls (Remark 2.11, Eq. 20)."""

import math

import pytest
import torch

from ndh.greeks import (
    european_call_delta,
    european_call_gamma,
    european_call_price,
    lookback_call_delta_gamma,
    lookback_call_price,
)
from ndh.market import TimeGrid, simulate_gbm

D = torch.float64
SIGMA = 0.2
T30 = 30 / 365
S = torch.tensor([0.9, 0.97, 1.0, 1.03, 1.1], dtype=D)
M = torch.tensor([1.0, 1.0, 1.0, 1.04, 1.12], dtype=D)
TAU = torch.full((5,), 20 / 365, dtype=D)


def autograd_greeks(price_fn, s):
    s = s.clone().requires_grad_(True)
    (d,) = torch.autograd.grad(price_fn(s).sum(), s, create_graph=True)
    (g,) = torch.autograd.grad(d.sum(), s)
    return d.detach(), g.detach()


# ---------------------------------------------------------------- European


def test_european_price_known_value():
    """At the money, sigma 20%, 30 days, r = 0: 0.022872 (also about 0.4 sigma sqrt(T))."""
    p = european_call_price(torch.tensor(1.0, dtype=D), torch.tensor(T30, dtype=D), SIGMA)
    assert p.item() == pytest.approx(0.0228715063, abs=1e-9)


def test_european_delta_gamma_are_derivatives_of_the_price():
    d, g = autograd_greeks(lambda s: european_call_price(s, TAU, SIGMA), S)
    assert torch.allclose(european_call_delta(S, TAU, SIGMA), d, atol=1e-12)
    assert torch.allclose(european_call_gamma(S, TAU, SIGMA), g, atol=1e-10)


def test_european_delta_limits():
    assert torch.all(
        (european_call_delta(S, TAU, SIGMA) > 0) & (european_call_delta(S, TAU, SIGMA) < 1)
    )
    away = S[S != 1.0]  # away from the money, delta at expiry is 1 (in) or 0 (out)
    near_expiry = european_call_delta(away, torch.full_like(away, 1e-10), SIGMA)
    assert torch.allclose(near_expiry, (away > 1.0).to(D))
    at_the_money = european_call_delta(
        torch.tensor(1.0, dtype=D), torch.tensor(1e-10, dtype=D), SIGMA
    )
    assert at_the_money.item() == pytest.approx(0.5, abs=1e-4)


def test_european_matches_pfhedge():
    F = pytest.importorskip("pfhedge.nn.functional")
    lm, vol = torch.log(S), torch.full_like(S, SIGMA)
    assert torch.allclose(european_call_price(S, TAU, SIGMA), F.bs_european_price(lm, TAU, vol))
    assert torch.allclose(european_call_delta(S, TAU, SIGMA), F.bs_european_delta(lm, TAU, vol))
    assert torch.allclose(european_call_gamma(S, TAU, SIGMA), F.bs_european_gamma(lm, TAU, vol))


# ---------------------------------------------------------------- lookback


def test_lookback_price_bounds():
    """A lookback pays at least the European call with the same strike and at least what is
    already locked in, (M - K)^+."""
    v = lookback_call_price(S, M, TAU, SIGMA, 1.03)
    assert torch.all(v >= european_call_price(S, TAU, SIGMA, 1.03) - 1e-12)
    assert torch.all(v >= torch.clamp(M - 1.03, min=0) - 1e-12)


def test_lookback_price_at_maturity_is_the_payoff():
    v = lookback_call_price(S, M, torch.zeros_like(S), SIGMA, 1.03)
    assert torch.allclose(v, torch.clamp(torch.maximum(S, M) - 1.03, min=0), atol=1e-9)


def test_lookback_delta_gamma_match_finite_differences():
    d, g = lookback_call_delta_gamma(S, M, TAU, SIGMA, 1.03)
    h = 1e-4
    up = lookback_call_price(S + h, M, TAU, SIGMA, 1.03)
    mid = lookback_call_price(S, M, TAU, SIGMA, 1.03)
    dn = lookback_call_price(S - h, M, TAU, SIGMA, 1.03)
    assert torch.allclose(d, (up - dn) / (2 * h), atol=1e-7)
    assert torch.allclose(g, (up - 2 * mid + dn) / h**2, atol=1e-3)


def test_lookback_matches_pfhedge():
    F = pytest.importorskip("pfhedge.nn.functional")
    args = (torch.log(S / 1.03), torch.log(M / 1.03), TAU, torch.full_like(S, SIGMA))
    d, g = lookback_call_delta_gamma(S, M, TAU, SIGMA, 1.03)
    assert torch.allclose(
        lookback_call_price(S, M, TAU, SIGMA, 1.03), F.bs_lookback_price(*args, strike=1.03)
    )
    assert torch.allclose(d, F.bs_lookback_delta(*args, strike=1.03))
    assert torch.allclose(g, F.bs_lookback_gamma(*args, strike=1.03))


@pytest.mark.parametrize("checks_per_day,tolerance", [(1, 0.025), (24, 0.01)])
def test_lookback_formula_against_simulation(checks_per_day, tolerance):
    """Independent check of the formula, without pfhedge.

    The formula watches the price continuously, a simulation only at discrete times, so the
    simulated maximum is a little lower. Broadie, Glasserman and Kou (1999) correct for that:
    discrete price ~ exp(-a) * V(strike * exp(a)), a = 0.5826 sigma sqrt(dt). With the
    correction they agree within 1% for hourly checks; with only 30 daily checks the correction
    itself is cruder (about 1-2% here), hence the wider daily tolerance.
    """
    n_steps = 30 * checks_per_day
    dt = T30 / n_steps
    grid = TimeGrid(
        times=torch.arange(n_steps + 1, dtype=D) * dt, dt=dt, maturity=T30, mode="paper"
    )
    s = simulate_gbm(100_000, SIGMA, grid, generator=torch.Generator().manual_seed(0), dtype=D)
    mc = torch.clamp(s.max(dim=1).values - 1.03, min=0).mean().item()
    a = 0.5826 * SIGMA * math.sqrt(dt)
    one = torch.tensor(1.0, dtype=D)
    corrected = math.exp(-a) * lookback_call_price(
        one, one, torch.tensor(T30, dtype=D), SIGMA, 1.03 * math.exp(a)
    )
    assert corrected.item() == pytest.approx(mc, rel=tolerance)


def test_lookback_price_accepts_a_tensor_strike():
    """The daily formula passes K e^a as a tensor; it must give the same price as a float K."""
    s = torch.tensor([0.95, 1.0, 1.07], dtype=torch.float64)
    m = torch.tensor([1.0, 1.04, 1.07], dtype=torch.float64)
    as_float = lookback_call_price(s, m, 0.05, 0.2, 1.03)
    as_tensor = lookback_call_price(s, m, 0.05, 0.2, torch.tensor(1.03, dtype=torch.float64))
    assert torch.allclose(as_float, as_tensor, rtol=0, atol=1e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_daily_lookback_greeks_run_on_gpu_and_match_cpu():
    """Regression: on a GPU the daily greeks built K e^a on the CPU and torch.clamp refused to
    mix devices (Kaggle session 2, 1 Dec 2026). Every helper tensor must follow s's device."""
    s = torch.linspace(0.9, 1.1, 7, dtype=torch.float64)
    m = torch.maximum(s, torch.tensor(1.0, dtype=torch.float64))
    cpu = lookback_call_delta_gamma(s, m, 0.05, 0.2, 1.03, monitoring_dt=1 / 365)
    gpu = lookback_call_delta_gamma(s.cuda(), m.cuda(), 0.05, 0.2, 1.03, monitoring_dt=1 / 365)
    for a, b in zip(cpu, gpu, strict=True):
        assert b.device.type == "cuda"
        assert torch.allclose(a, b.cpu(), rtol=1e-10, atol=1e-12)
