"""Paper Section 3, Eq. (8): a feed-forward neural network.

    NN = W_L o sigma o W_{L-1} o ... o sigma o W_1

Each W_l is an affine map (weights and bias) and sigma is an activation applied elementwise.
Section 5 specifies "a four-layer feed-forward neural network with 32 hidden neurons in each
layer" and ReLU activations. We read "four-layer" as four hidden layers of 32 units, as in
the authors' code (``MultiLayerPerceptron`` with ``n_layers=4``); this is an assumption,
recorded in docs/05-deep-hedging.md.
"""

from __future__ import annotations

from torch import nn


class MultiLayerPerceptron(nn.Sequential):
    """``n_layers`` hidden layers of ``n_units`` ReLU neurons, then a linear output layer."""

    def __init__(
        self, in_features: int, out_features: int, n_layers: int = 4, n_units: int = 32
    ) -> None:
        layers: list[nn.Module] = []
        width = in_features
        for _ in range(n_layers):
            layers += [nn.Linear(width, n_units), nn.ReLU()]
            width = n_units
        layers.append(nn.Linear(width, out_features))
        super().__init__(*layers)
