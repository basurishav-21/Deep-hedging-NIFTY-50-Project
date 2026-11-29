"""Paper Section 4.2: tools to look at a hedger's decision rule.

Proposition 4.1 says the optimal hedge is a no-transaction band strategy: as a function of
the current holding, the next holding is flat inside a band and follows the edges outside it.

* :func:`response_curve` asks a hedger "given this market state, what will you hold next, for
  each possible current holding?". For a band strategy the curve is: equal to the lower edge,
  then the 45-degree line (no trade), then equal to the upper edge. If the unconstrained
  feed-forward network (Eq. 9) learns this shape by itself, that supports Prop. 4.1.
* :func:`band_vs_log_moneyness` gives the band edges across prices at one time, as in the
  paper's Figure 3.
"""

from __future__ import annotations

import torch

from ndh.hedgers.band_network import NoTransactionBandHedger, clamp
from ndh.hedgers.feedforward import FeedForwardHedger
from ndh.hedgers.whalley_wilmott import WhalleyWilmottHedger
from ndh.market import TimeGrid
from ndh.options import OptionSpec


def _state_prices(
    option: OptionSpec, log_moneyness: torch.Tensor, step: int, grid: TimeGrid
) -> torch.Tensor:
    """Price paths that are flat at S = K exp(log_moneyness) up to time t_step.

    Only the time-t_step inputs are used below, so the path before it does not matter
    (except through the lookback's running maximum, which is then the current price).
    """
    s = option.strike * torch.exp(log_moneyness)
    return s.unsqueeze(1).expand(len(s), grid.n_steps + 1).clone()


@torch.no_grad()
def response_curve(
    hedger: torch.nn.Module,
    grid: TimeGrid,
    sigma: float,
    log_moneyness: float,
    step: int,
    holdings: torch.Tensor,
) -> torch.Tensor:
    """Next holding chosen at t_step, for each current holding in ``holdings``."""
    option = hedger.option
    lm = torch.full_like(holdings, log_moneyness)
    prices = _state_prices(option, lm, step, grid)
    if isinstance(hedger, FeedForwardHedger):
        features = option.features(prices, grid, sigma)[:, step]
        delta = option.delta(prices, grid, sigma)[:, step]
        x = torch.cat([features, holdings.unsqueeze(1)], dim=1)
        return delta + torch.tanh(hedger.mlp(x).squeeze(1))
    if isinstance(hedger, NoTransactionBandHedger | WhalleyWilmottHedger):
        lower, upper = hedger.bands(prices, grid, sigma)
        return clamp(holdings, lower[:, step], upper[:, step])
    raise TypeError(f"unsupported hedger: {type(hedger).__name__}")


@torch.no_grad()
def band_vs_log_moneyness(
    hedger: torch.nn.Module,
    grid: TimeGrid,
    sigma: float,
    log_moneyness: torch.Tensor,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(lower edge, upper edge, Black-Scholes delta) across prices at t_step (Figure 3)."""
    option = hedger.option
    prices = _state_prices(option, log_moneyness, step, grid)
    lower, upper = hedger.bands(prices, grid, sigma)
    delta = option.delta(prices, grid, sigma)
    return lower[:, step], upper[:, step], delta[:, step]
