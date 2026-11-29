"""Paper Section 3, Eqs. (10)-(11), and the training protocol of Section 5.

Training (Eq. 10, with Adam instead of plain gradient descent, as Section 5 states):
    each iteration simulates fresh paths, hedges them, computes the loss
    E[exp(-lambda P)] (the negative expected exponential utility, the "Loss" of Figs. 4 and 6),
    and takes one Adam step with the defaults of Kingma and Ba (2014).

Evaluation (Eq. 11): after training, the hedger is frozen and run on ``n_eval`` fresh batches
(20 in the paper). Each batch gives a loss and a price rho(P) = log(loss) / lambda; we report
their averages, the paper's "utility" (-loss) and "price".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from tqdm import tqdm

from ndh.market import TimeGrid, simulate_gbm
from ndh.options import OptionSpec
from ndh.pnl import terminal_wealth
from ndh.risk import expected_exponential_loss, loss_to_entropic


@dataclass
class MarketSetup:
    """Everything needed to simulate and hedge one batch."""

    option: OptionSpec
    grid: TimeGrid
    sigma: float | tuple[float, float]  # one volatility, or a (low, high) range sampled per path
    cost: float
    lam: float = 1.0
    scheme: str = "exact"
    device: str = "cpu"


def simulate_wealth(
    hedger: nn.Module, setup: MarketSetup, n_paths: int, generator: torch.Generator
) -> torch.Tensor:
    """Simulate ``n_paths`` futures, hedge them, return final wealth P(-Z, S, delta) (Eq. 4).

    With a (low, high) volatility range, each path gets its own sigma drawn uniformly from
    the range; the hedger sees that sigma among its inputs, as Section 5 already provides.
    """
    sigma = setup.sigma
    if isinstance(sigma, tuple | list):
        low, high = sigma
        u = torch.rand(n_paths, generator=generator, device=setup.device)
        sigma = low + (high - low) * u
    prices = simulate_gbm(
        n_paths, sigma, setup.grid, scheme=setup.scheme, generator=generator, device=setup.device
    )
    hedge = hedger(prices, setup.grid, sigma)
    return terminal_wealth(setup.option.payoff(prices), prices, hedge, setup.cost)


def train(
    hedger: nn.Module,
    setup: MarketSetup,
    n_paths: int,
    n_iterations: int,
    lr: float = 1e-3,
    generator: torch.Generator | None = None,
    progress: bool = False,
) -> list[float]:
    """Train ``hedger`` in place; returns the training loss E[exp(-lambda P)] per iteration."""
    optimizer = torch.optim.Adam(hedger.parameters(), lr=lr)
    history: list[float] = []
    hedger.train()
    for _ in tqdm(range(n_iterations), disable=not progress, desc="training"):
        wealth = simulate_wealth(hedger, setup, n_paths, generator)
        loss = expected_exponential_loss(wealth, setup.lam)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return history


@dataclass
class Evaluation:
    loss: float  # mean of E[exp(-lambda P)] over the evaluation batches
    loss_std: float
    price: float  # mean of rho(P) = log(loss) / lambda: pi(-Z), and the price since pi(0) = 0
    price_std: float

    @property
    def utility(self) -> float:
        """The paper's "utility" (Tables B1, B3): the negative of the loss."""
        return -self.loss

    def as_dict(self) -> dict:
        return {**asdict(self), "utility": self.utility}


@torch.no_grad()
def evaluate(
    hedger: nn.Module,
    setup: MarketSetup,
    n_paths: int,
    n_eval: int = 20,
    generator: torch.Generator | None = None,
) -> Evaluation:
    """Eq. (11): average loss and price over ``n_eval`` fresh batches with the hedger frozen."""
    hedger.eval()
    losses, prices = [], []
    for _ in range(n_eval):
        wealth = simulate_wealth(hedger, setup, n_paths, generator)
        loss = expected_exponential_loss(wealth, setup.lam).item()
        losses.append(loss)
        prices.append(loss_to_entropic(loss, setup.lam))
    losses_t, prices_t = torch.tensor(losses), torch.tensor(prices)
    spread = (lambda t: t.std().item()) if n_eval > 1 else (lambda t: 0.0)
    return Evaluation(
        losses_t.mean().item(), spread(losses_t), prices_t.mean().item(), spread(prices_t)
    )
