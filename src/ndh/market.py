"""Paper Section 2.1: the market.

* Eq. (1): the price process, geometric Brownian motion with zero drift.
* Eq. (2): the proportional transaction cost.
* Examples 2.1 and 2.2: the European and lookback call payoffs.

Shapes: every price or hedge tensor is ``(n_paths, n_times)``, i.e. one row per simulated
path and one column per time point t_0, t_1, ..., t_n. A hedge tensor has one column per
trading interval: column i is the number of shares held from t_i to t_{i+1}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# --------------------------------------------------------------------------------------
# Time grid
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeGrid:
    """Discrete time points t_0 = 0, t_1, ..., t_n of Section 2.1.

    Attributes:
        times: nominal times t_i in years, shape ``(n_steps + 1,)``. Used for the
            "time to maturity" input T - t_i that the hedging networks receive.
        dt: step length in years.
        maturity: T in years.
        mode: ``"paper"``, ``"authors"`` or ``"authors_driftfree"`` (see :func:`make_time_grid`).
    """

    times: torch.Tensor
    dt: float
    maturity: float
    mode: str

    @property
    def n_steps(self) -> int:
        return len(self.times) - 1

    @property
    def time_to_maturity(self) -> torch.Tensor:
        """T - t_i for every time point."""
        return self.maturity - self.times


def make_time_grid(maturity_days: int, days_per_year: int = 365, mode: str = "paper") -> TimeGrid:
    """Build the time grid.

    ``mode="paper"``: t = 0, 1/365, ..., 30/365 as stated in Section 5 (30 hedging steps).

    ``mode="authors"``: reproduces the authors' public code, which computes the number of
    time points as ``int((30/365) / (1/365))``. In floating point that is
    ``int(29.999...) = 29`` points, i.e. 28 hedging steps; their time labels are
    0, 1/365, ..., 28/365 while T stays 30/365. This is why the paper's p(0) = 0.022101
    equals the Black-Scholes price for 28 days. Use it only to compare with the paper's
    tables (decision recorded in docs/02-market.md).

    ``mode="authors_driftfree"``: the same 28 steps and time labels, but prices simulated
    without the notebook's drift (E[S_T] = 1, as Eq. 1 says). The paper's tables appear to
    come from this version (docs/08-replication.md, section 6.1).
    """
    dt = 1.0 / days_per_year
    maturity = maturity_days / days_per_year
    if mode == "paper":
        n_points = maturity_days + 1
    elif mode in {"authors", "authors_driftfree"}:
        n_points = int(maturity / dt)  # deliberately reproduces the floating-point truncation
    else:
        raise ValueError(f"unknown time grid mode: {mode!r}")
    times = torch.arange(n_points, dtype=torch.float64) * dt
    return TimeGrid(times=times, dt=dt, maturity=maturity, mode=mode)


# --------------------------------------------------------------------------------------
# Eq. (1): geometric Brownian motion with zero drift
# --------------------------------------------------------------------------------------


def per_path(sigma, like: torch.Tensor):
    """A float stays a float; a tensor of one volatility per path becomes a column
    ``(n_paths, 1)`` that broadcasts across time steps."""
    if isinstance(sigma, torch.Tensor):
        return sigma.to(like).reshape(-1, 1)
    return sigma


def simulate_gbm(
    n_paths: int,
    sigma: float | torch.Tensor,
    grid: TimeGrid,
    s0: float = 1.0,
    scheme: str = "exact",
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Simulate price paths of Eq. (1): Delta S_{t_i} = sigma * S_{t_i} * Delta W_{t_i}.

    Args:
        n_paths: number of Monte Carlo paths.
        sigma: volatility (the paper uses 0.2), or a tensor with one volatility per path
            (used to train across NIFTY's historical range of volatility, Phase 9).
        grid: time grid from :func:`make_time_grid`.
        s0: initial price (the paper uses 1).
        scheme: ``"euler"`` applies Eq. (1) literally, S_{i+1} = S_i (1 + sigma Delta W_i).
            ``"exact"`` (default) uses the exact solution of the same process,
            S_{i+1} = S_i exp(sigma Delta W_i - sigma^2 dt / 2), which keeps prices
            strictly positive as Section 2.1 requires. The two agree as dt -> 0.
            On the ``"authors"`` grid only ``"exact"`` is allowed: it reproduces their code.
        generator: optional ``torch.Generator`` for reproducible draws.

    Returns:
        Tensor of shape ``(n_paths, n_steps + 1)``; column 0 equals ``s0``.
    """
    n_steps = grid.n_steps
    dt = grid.dt
    z = torch.randn(n_paths, n_steps, generator=generator, dtype=dtype, device=device)
    dw = math.sqrt(dt) * z  # Brownian increments Delta W_{t_i} ~ N(0, dt)
    sigma = per_path(sigma, dw)

    if grid.mode == "authors":
        if scheme != "exact":
            raise ValueError("the authors' grid is only defined for scheme='exact'")
        # Their code: S = exp(sigma * W - sigma^2 * t / 2) with t = linspace(0, T, n_points).
        # The variance uses n_steps * dt (28 days) but the drift correction uses T (30 days),
        # exactly as in their implementation.
        w = torch.cat([torch.zeros(n_paths, 1, dtype=dtype, device=device), dw.cumsum(1)], 1)
        t = torch.linspace(0.0, grid.maturity, n_steps + 1, dtype=dtype, device=device)
        return s0 * torch.exp(sigma * w - 0.5 * sigma**2 * t)

    if scheme == "euler":
        growth = 1.0 + sigma * dw
    elif scheme == "exact":
        growth = torch.exp(sigma * dw - 0.5 * sigma**2 * dt)
    else:
        raise ValueError(f"unknown scheme: {scheme!r}")
    ones = torch.ones(n_paths, 1, dtype=dtype, device=device)
    return s0 * torch.cat([ones, growth.cumprod(1)], 1)


# --------------------------------------------------------------------------------------
# Eq. (2): proportional transaction cost
# --------------------------------------------------------------------------------------


def cost_increments(prices: torch.Tensor, hedge: torch.Tensor, cost: float) -> torch.Tensor:
    """Eq. (2): Delta C_{t_i} = c * S_{t_i} * |Delta delta_{t_i}|, one value per trade.

    Args:
        prices: ``(n_paths, n_steps + 1)``.
        hedge: ``(n_paths, n_steps)``; column i = shares held over [t_i, t_{i+1}].
        cost: cost rate c in [0, 1).

    The position before t_0 is zero (Section 2.1: delta_0 = 0 before any trade), so the
    first trade costs c * S_{t_0} * |hedge[:, 0]|. As in the paper (below Eq. 5), closing
    the position at maturity is free.

    Returns:
        ``(n_paths, n_steps)``: cost paid at each t_i.
    """
    if not 0.0 <= cost < 1.0:
        raise ValueError("cost rate c must lie in [0, 1)")
    if hedge.shape[-1] != prices.shape[-1] - 1:
        raise ValueError("hedge must have one column fewer than prices")
    previous = torch.cat([torch.zeros_like(hedge[:, :1]), hedge[:, :-1]], dim=1)
    return cost * prices[:, :-1] * (hedge - previous).abs()


def total_cost(prices: torch.Tensor, hedge: torch.Tensor, cost: float) -> torch.Tensor:
    """C_T(S, delta): total transaction cost paid until maturity, shape ``(n_paths,)``."""
    return cost_increments(prices, hedge, cost).sum(dim=1)


# --------------------------------------------------------------------------------------
# Examples 2.1 and 2.2: payoffs
# --------------------------------------------------------------------------------------


def european_call_payoff(prices: torch.Tensor, strike: float = 1.0) -> torch.Tensor:
    """Example 2.1: Z = max(S_T - K, 0). Shape ``(n_paths,)``."""
    return torch.clamp(prices[:, -1] - strike, min=0.0)


def lookback_call_payoff(prices: torch.Tensor, strike: float = 1.03) -> torch.Tensor:
    """Example 2.2: Z = max(max_{0 <= t_i <= T} S_{t_i} - K, 0), fixed strike.

    The maximum runs over every time point including t_0, as written in the paper.
    """
    return torch.clamp(prices.max(dim=1).values - strike, min=0.0)
