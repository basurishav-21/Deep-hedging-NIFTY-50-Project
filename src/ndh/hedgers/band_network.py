"""Paper Section 4.1, Eqs. (12)-(13): the no-transaction band network (the paper's contribution).

    (b_l, b_u) = NN(I_{t_i}),     delta_{t_{i+1}} = clamp(delta_{t_i}, b_l, b_u)

The network outputs a band [b_l, b_u]. If the current holding is inside the band, nothing is
traded; if it is outside, it is moved to the nearest edge. The network does NOT take the
current holding as an input, which removes the "action dependence" of Eq. (9).

Section 5 (i): "Two outputs of the neural network are applied with LeakyReLU with negative
slope 0.01 and then added and subtracted to the Black-Scholes' delta to get b_u and b_l."

Section 4.1 tips:
* an inverted band (b_l > b_u) is given the natural definition clamp = (b_l + b_u) / 2;
* "introducing a small slope in [the clamped] regions may help backpropagating losses".
  The paper does not say whether its experiments used this, and the authors' code does not.
  ``clamp_slope`` (default 0, as in their code) adds that slope to the GRADIENT only; the
  holdings themselves are unchanged, so the strategy is still exactly a band strategy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as fn
from torch import nn

from ndh.hedgers.mlp import MultiLayerPerceptron
from ndh.market import TimeGrid
from ndh.options import OptionSpec


def clamp(
    x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, slope: float = 0.0
) -> torch.Tensor:
    """Eq. (13): lower if x < lower, x if lower <= x <= upper, upper if x > upper.

    If lower > upper the result is (lower + upper) / 2 (Section 4.1).
    ``slope`` > 0 gives the clamped regions a small gradient with respect to ``x`` without
    changing the returned values.
    """
    out = torch.minimum(torch.maximum(x, lower), upper)
    out = torch.where(lower <= upper, out, 0.5 * (lower + upper))
    if slope:
        clamped = (x < lower) | (x > upper) | (lower > upper)
        out = out + slope * (x - x.detach()) * clamped  # forward value unchanged
    return out


class NoTransactionBandHedger(nn.Module):
    def __init__(
        self,
        option: OptionSpec,
        n_layers: int = 4,
        n_units: int = 32,
        clamp_slope: float = 0.0,
    ) -> None:
        super().__init__()
        self.option = option
        self.clamp_slope = clamp_slope
        # inputs: I_t only, no current holding; outputs: the two band half-widths
        self.mlp = MultiLayerPerceptron(option.n_features, 2, n_layers, n_units)

    def bands(
        self, prices: torch.Tensor, grid: TimeGrid, sigma: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(b_l, b_u) at every decision time, each ``(n_paths, n_steps)``.

        Because the inputs do not depend on the holdings, all time steps go through the
        network in one batch: same result as step by step, much faster.
        """
        features = self.option.features(prices, grid, sigma)  # (n_paths, n_steps, k)
        bs_delta = self.option.delta(prices, grid, sigma)
        widths = fn.leaky_relu(self.mlp(features), negative_slope=0.01)
        return bs_delta - widths[..., 0], bs_delta + widths[..., 1]

    def forward(self, prices: torch.Tensor, grid: TimeGrid, sigma: float) -> torch.Tensor:
        lower, upper = self.bands(prices, grid, sigma)
        holding = torch.zeros_like(prices[:, 0])  # no shares before t_0
        hedges = []
        for i in range(grid.n_steps):
            holding = clamp(holding, lower[:, i], upper[:, i], self.clamp_slope)
            hedges.append(holding)
        return torch.stack(hedges, dim=1)
