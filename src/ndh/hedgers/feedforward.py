"""Paper Section 3, Eq. (9): the feed-forward deep hedger of Buehler et al. (2019).

    delta_{t_{i+1}} = NN(I_{t_i}, delta_{t_i})

The network sees the current information AND the current holding, and outputs the next
holding. Section 5 (ii): "Tanh is applied to the output and then added to the Black-Scholes'
delta to get the hedge ratio." Because each decision takes the previous one as an input, the
30 decisions must be computed one after another: the "action dependence" the paper blames
for slow training.
"""

from __future__ import annotations

import torch
from torch import nn

from ndh.hedgers.mlp import MultiLayerPerceptron
from ndh.market import TimeGrid
from ndh.options import OptionSpec


class FeedForwardHedger(nn.Module):
    def __init__(self, option: OptionSpec, n_layers: int = 4, n_units: int = 32) -> None:
        super().__init__()
        self.option = option
        # inputs: I_t plus the current holding delta_t
        self.mlp = MultiLayerPerceptron(option.n_features + 1, 1, n_layers, n_units)

    def forward(self, prices: torch.Tensor, grid: TimeGrid, sigma: float) -> torch.Tensor:
        features = self.option.features(prices, grid, sigma)  # (n_paths, n_steps, k)
        bs_delta = self.option.delta(prices, grid, sigma)  # (n_paths, n_steps)
        holding = torch.zeros_like(prices[:, 0])  # no shares before t_0
        hedges = []
        for i in range(grid.n_steps):
            x = torch.cat([features[:, i], holding.unsqueeze(1)], dim=1)
            holding = bs_delta[:, i] + torch.tanh(self.mlp(x).squeeze(1))
            hedges.append(holding)
        return torch.stack(hedges, dim=1)
