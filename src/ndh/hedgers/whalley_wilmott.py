"""Paper Remark 4.2, Eq. (20): the asymptotically optimal band of Whalley and Wilmott (1997).

    Delta - b_l = b_u - Delta = (3 c S_t Gamma^2 / (2 lambda))^(1/3) + o(c^(1/3))

For exponential utility and small proportional cost c, the optimal no-transaction band is
centred on the Black-Scholes delta, with this half-width (Gamma = Black-Scholes gamma). It
needs no training. The paper calls it the "Asymptotic solution" and uses it as the third
method in every experiment. For the lookback option the paper uses "numerically computed
Black-Scholes delta and gamma" of the lookback; we use ndh.greeks (see docs/04-pricing.md).
"""

from __future__ import annotations

import torch
from torch import nn

from ndh.hedgers.band_network import clamp
from ndh.market import TimeGrid
from ndh.options import OptionSpec


def whalley_wilmott_half_width(
    spot: torch.Tensor, gamma: torch.Tensor, cost: float, lam: float = 1.0
) -> torch.Tensor:
    """Eq. (20): (3 c S Gamma^2 / (2 lambda))^(1/3)."""
    if lam <= 0:
        raise ValueError("lambda must be positive")
    return (1.5 * cost * spot * gamma.square() / lam).pow(1.0 / 3.0)


class WhalleyWilmottHedger(nn.Module):
    """Band strategy with the Eq. (20) band: clamp the holding into [Delta - w, Delta + w].

    Has no trainable parameters. With c = 0 the band has zero width and this is exactly the
    Black-Scholes delta hedge.
    """

    def __init__(self, option: OptionSpec, cost: float, lam: float = 1.0) -> None:
        super().__init__()
        self.option = option
        self.cost = cost
        self.lam = lam

    def bands(
        self, prices: torch.Tensor, grid: TimeGrid, sigma: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.option.delta(prices, grid, sigma)
        gamma = self.option.gamma(prices, grid, sigma)
        width = whalley_wilmott_half_width(prices[:, :-1], gamma, self.cost, self.lam)
        return delta - width, delta + width

    def forward(self, prices: torch.Tensor, grid: TimeGrid, sigma: float) -> torch.Tensor:
        lower, upper = self.bands(prices, grid, sigma)
        holding = torch.zeros_like(prices[:, 0])  # no shares before t_0
        hedges = []
        for i in range(grid.n_steps):
            holding = clamp(holding, lower[:, i], upper[:, i])
            hedges.append(holding)
        return torch.stack(hedges, dim=1)
