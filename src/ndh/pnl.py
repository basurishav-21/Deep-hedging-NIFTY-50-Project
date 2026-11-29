"""Paper Section 2.3: hedging and pricing.

* Eq. (5): capital gains from trading, (delta . S)_T = sum_i delta_{t_i} Delta S_{t_i}.
* Eq. (4): final wealth P(-Z, S, delta) = -Z(S) + (delta . S)_T - C_T(S, delta).
* Eq. (6): optimal convex risk measure pi_u(-Z) = inf over delta of rho_u(P(-Z, S, delta)).
* Eq. (7): utility indifference price p_u(Z) = pi_u(-Z) - pi_u(0).
* Remark 2.11: the Black-Scholes delta hedge.

Shapes follow ndh.market: prices ``(n_paths, n_steps + 1)``, hedges ``(n_paths, n_steps)``.
Eq. (6) is a minimisation over all strategies; the neural networks of Phases 5-6 carry it
out. This module provides the pieces it is built from, plus Eq. (6) over the simple family
"h times the delta hedge", used to test Proposition 2.8 exactly.
"""

from __future__ import annotations

import torch
from scipy.optimize import minimize_scalar

from ndh.greeks import european_call_delta, lookback_call_delta_gamma
from ndh.market import TimeGrid, total_cost
from ndh.risk import entropic_risk


def hedge_gains(prices: torch.Tensor, hedge: torch.Tensor) -> torch.Tensor:
    """Eq. (5): sum over i of delta_{t_i} * (S_{t_{i+1}} - S_{t_i}). Shape ``(n_paths,)``."""
    if hedge.shape[-1] != prices.shape[-1] - 1:
        raise ValueError("hedge must have one column fewer than prices")
    return (hedge * torch.diff(prices, dim=1)).sum(dim=1)


def terminal_wealth(
    payoff: torch.Tensor, prices: torch.Tensor, hedge: torch.Tensor, cost: float
) -> torch.Tensor:
    """Eq. (4): P(-Z, S, delta) = -Z(S) + (delta . S)_T - C_T(S, delta).

    ``payoff`` is Z, what the dealer owes the customer (pass zeros for "no liability").
    Closing the position at maturity is free, as the paper states below Eq. (5).
    """
    return -payoff + hedge_gains(prices, hedge) - total_cost(prices, hedge, cost)


def indifference_price(risk_with_liability: float, risk_without_liability: float) -> float:
    """Eq. (7): p_u(Z) = pi_u(-Z) - pi_u(0)."""
    return risk_with_liability - risk_without_liability


# --------------------------------------------------------------------------------------
# Remark 2.11: Black-Scholes delta hedges
# --------------------------------------------------------------------------------------


def european_delta_hedge(
    prices: torch.Tensor, grid: TimeGrid, sigma: float, strike: float = 1.0
) -> torch.Tensor:
    """Hold the Black-Scholes delta N(d1) over each interval [t_i, t_{i+1}]."""
    tau = grid.time_to_maturity[:-1].to(prices)  # T - t_i at each decision time
    return european_call_delta(prices[:, :-1], tau, sigma, strike)


def lookback_delta_hedge(
    prices: torch.Tensor, grid: TimeGrid, sigma: float, strike: float = 1.03
) -> torch.Tensor:
    """Hold the lookback's Black-Scholes delta, using the running maximum so far."""
    tau = grid.time_to_maturity[:-1].to(prices)
    running_max = torch.cummax(prices, dim=1).values[:, :-1]
    delta, _ = lookback_call_delta_gamma(prices[:, :-1], running_max, tau, sigma, strike)
    return delta


# --------------------------------------------------------------------------------------
# Eq. (6) over a one-parameter family (used to test Proposition 2.8)
# --------------------------------------------------------------------------------------


def optimal_risk_scaled_hedge(
    liability: torch.Tensor,
    prices: torch.Tensor,
    base_hedge: torch.Tensor,
    cost: float,
    lam: float = 1.0,
    bounds: tuple[float, float] = (-3.0, 3.0),
) -> tuple[float, float]:
    """Eq. (6) restricted to strategies h * base_hedge: min over h of rho(P(liability, S, h base)).

    ``liability`` plays the role of X in Prop. 2.8, i.e. the payoff received (``-Z`` for a sold
    option). Because P is concave in h and rho is convex and non-increasing, the objective is
    convex in h, so a bounded 1-D search finds the minimum. Returns (minimum risk, best h).
    """
    gains = hedge_gains(prices, base_hedge)

    def risk(h: float) -> float:
        wealth = liability + h * gains - total_cost(prices, h * base_hedge, cost)
        return entropic_risk(wealth.double(), lam).item()

    res = minimize_scalar(risk, bounds=bounds, method="bounded", options={"xatol": 1e-10})
    return float(res.fun), float(res.x)
