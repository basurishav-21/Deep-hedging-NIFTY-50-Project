"""Black-Scholes prices, deltas and gammas with zero interest rate (paper Remark 2.11, Eq. 20).

The paper needs these in three places:
* Remark 2.11 / Prop. 2.10: the delta hedge, which replicates the option when c = 0;
* Section 5: both networks add their output to the Black-Scholes delta;
* Remark 4.2, Eq. (20): the Whalley-Wilmott band uses delta and gamma.

European call: the standard Black-Scholes formulas with r = 0.

Lookback call (fixed strike K, running maximum M): the paper says only that delta and gamma
were "numerically computed". We use the exact continuous-monitoring price of Conze and
Viswanathan (1991) with the zero-rate limit taken by hand (derivation in docs/04-pricing.md),
and obtain delta and gamma by automatic differentiation. This is the same approach as the
authors' own library, pfhedge (``BSLookbackOption``), which our tests check against.

All inputs are tensors that broadcast together; ``tau`` is time to maturity in years.
"""

from __future__ import annotations

import math

import torch

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_MIN_TAU = 1e-12  # keeps formulas finite at maturity


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x**2) / _SQRT_2PI


def _d1(log_moneyness: torch.Tensor, tau: torch.Tensor, sigma) -> torch.Tensor:
    vol_sqrt_t = sigma * torch.sqrt(tau.clamp(min=_MIN_TAU))
    return (log_moneyness + 0.5 * vol_sqrt_t**2) / vol_sqrt_t


# --------------------------------------------------------------------------------------
# European call (Example 2.1)
# --------------------------------------------------------------------------------------


def european_call_price(s, tau, sigma, strike: float = 1.0) -> torch.Tensor:
    """C = S N(d1) - K N(d2) with r = 0."""
    s, tau = torch.as_tensor(s), torch.as_tensor(tau, dtype=torch.as_tensor(s).dtype)
    d1 = _d1(torch.log(s / strike), tau, sigma)
    d2 = d1 - sigma * torch.sqrt(tau.clamp(min=_MIN_TAU))
    return s * normal_cdf(d1) - strike * normal_cdf(d2)


def european_call_delta(s, tau, sigma, strike: float = 1.0) -> torch.Tensor:
    """Delta = N(d1): shares to hold to offset the option's price moves (Remark 2.11)."""
    s, tau = torch.as_tensor(s), torch.as_tensor(tau, dtype=torch.as_tensor(s).dtype)
    return normal_cdf(_d1(torch.log(s / strike), tau, sigma))


def european_call_gamma(s, tau, sigma, strike: float = 1.0) -> torch.Tensor:
    """Gamma = phi(d1) / (S sigma sqrt(tau)): how fast delta changes as S moves."""
    s, tau = torch.as_tensor(s), torch.as_tensor(tau, dtype=torch.as_tensor(s).dtype)
    vol_sqrt_t = sigma * torch.sqrt(tau.clamp(min=_MIN_TAU))
    return normal_pdf(_d1(torch.log(s / strike), tau, sigma)) / (s * vol_sqrt_t)


# --------------------------------------------------------------------------------------
# Lookback call with fixed strike (Example 2.2)
# --------------------------------------------------------------------------------------


def lookback_call_price(
    s, running_max, tau, sigma, strike: float | torch.Tensor = 1.03
) -> torch.Tensor:
    """Fixed-strike lookback call, continuous monitoring, r = 0.

    With L = max(M, K) and d1 = [log(S/L) + sigma^2 tau / 2] / (sigma sqrt(tau)):

        V = (M - K)^+ + S N(d1) - L N(d2)
            + S [ N(d1) (log(S/L) + sigma^2 tau / 2) + sigma sqrt(tau) phi(d1) ]

    The first three terms are an ordinary call struck at L (plus any profit already locked
    in); the bracket is the extra value of being paid the maximum instead of the final price.
    """
    s = torch.as_tensor(s)
    # Every input follows s onto its device (CPU or GPU); a CPU strike with GPU prices fails.
    m = torch.as_tensor(running_max, dtype=s.dtype, device=s.device)
    tau = torch.as_tensor(tau, dtype=s.dtype, device=s.device)
    strike = torch.as_tensor(strike, dtype=s.dtype, device=s.device)
    level = torch.clamp(m, min=strike)  # L = max(M, K)
    log_sl = torch.log(s / level)
    vol_sqrt_t = sigma * torch.sqrt(tau.clamp(min=_MIN_TAU))
    d1 = (log_sl + 0.5 * vol_sqrt_t**2) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    locked_in = torch.clamp(m - strike, min=0.0)
    call_on_level = s * normal_cdf(d1) - level * normal_cdf(d2)
    max_premium = s * (
        normal_cdf(d1) * (log_sl + 0.5 * vol_sqrt_t**2) + vol_sqrt_t * normal_pdf(d1)
    )
    return locked_in + call_on_level + max_premium


BGK_BETA = 0.5826  # Broadie, Glasserman and Kou (1997): -zeta(1/2) / sqrt(2 pi)


def lookback_call_price_daily(
    s, running_max, tau, sigma, strike: float = 1.03, dt: float = 1 / 365
) -> torch.Tensor:
    """Fixed-strike lookback call when the maximum is taken over prices ``dt`` apart.

    Broadie, Glasserman and Kou (1997, 1999): a maximum checked at discrete times is, to
    first order, the continuous maximum shifted down by the factor exp(-a), with
    a = 0.5826 sigma sqrt(dt). For the payoff (max - K)^+ with the part M already observed
    (and exact), (max(M, e^-a X) - K)^+ = e^-a (max(M e^a, X) - K e^a)^+, so

        V_daily(S, M, K) = e^-a V(S, M e^a, K e^a)

    with V the continuous-monitoring formula. Used for the lookback benchmark "both ways"
    (Phase 8); the networks keep the continuous delta, as in the paper and pfhedge.
    """
    s = torch.as_tensor(s)
    a = BGK_BETA * torch.as_tensor(sigma, dtype=s.dtype, device=s.device) * math.sqrt(dt)
    shift = torch.exp(a)
    m = torch.as_tensor(running_max, dtype=s.dtype, device=s.device)
    return lookback_call_price(s, m * shift, tau, sigma, strike * shift) / shift


def lookback_call_delta_gamma(
    s, running_max, tau, sigma, strike: float = 1.03, monitoring_dt: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Delta and gamma of the lookback price with respect to S (M held fixed).

    ``monitoring_dt`` None: the continuous-monitoring formula; a step length: the daily
    (discretely monitored) price of :func:`lookback_call_price_daily`.
    Computed by automatic differentiation of the exact formula, so they are exact to
    floating-point precision. Returned tensors carry no gradient history.
    """
    with torch.enable_grad():
        s_ = torch.as_tensor(s).detach().clone().requires_grad_(True)
        if monitoring_dt is None:
            price = lookback_call_price(s_, running_max, tau, sigma, strike)
        else:
            price = lookback_call_price_daily(s_, running_max, tau, sigma, strike, monitoring_dt)
        (delta,) = torch.autograd.grad(price.sum(), s_, create_graph=True)
        (gamma,) = torch.autograd.grad(delta.sum(), s_)
    return delta.detach(), gamma.detach()
