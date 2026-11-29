"""Hedging strategies. Every hedger maps simulated (or real) prices to holdings:

    hedger(prices, grid, sigma) -> hedge of shape (n_paths, n_steps)

where column i is the number of shares held over [t_i, t_{i+1}], decided using only
information available at t_i.
"""

from ndh.hedgers.band_network import NoTransactionBandHedger, clamp
from ndh.hedgers.feedforward import FeedForwardHedger
from ndh.hedgers.mlp import MultiLayerPerceptron
from ndh.hedgers.whalley_wilmott import WhalleyWilmottHedger, whalley_wilmott_half_width

__all__ = [
    "FeedForwardHedger",
    "MultiLayerPerceptron",
    "NoTransactionBandHedger",
    "WhalleyWilmottHedger",
    "clamp",
    "whalley_wilmott_half_width",
]
