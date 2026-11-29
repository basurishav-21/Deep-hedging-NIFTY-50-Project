"""Phase 5 tests: the training loop (Eq. 10), evaluation (Eq. 11) and the paper's cost grid."""

import math
from pathlib import Path

import pytest
import torch

from ndh.config import cost_grid, load_config
from ndh.hedgers import FeedForwardHedger
from ndh.market import make_time_grid
from ndh.options import OptionSpec
from ndh.train import MarketSetup, evaluate, simulate_wealth, train
from ndh.utils import set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def setup(cost=1e-3, kind="european"):
    option = OptionSpec(kind, 1.0 if kind == "european" else 1.03)
    return MarketSetup(option, make_time_grid(30), 0.2, cost)


def test_paper_cost_grid():
    """Section 5: 22 costs, c = 0 and exp(-10), exp(-9.75), ..., exp(-5) (Tables B1-B4)."""
    costs = cost_grid(load_config(CONFIGS / "base.yaml"))
    assert len(costs) == 22
    assert costs[0] == 0.0
    assert costs[1] == pytest.approx(0.000045, abs=5e-7)  # first row of Table B1
    assert costs[-1] == pytest.approx(0.006738, abs=5e-7)  # last row
    assert costs[11] == pytest.approx(math.exp(-7.5))  # 0.000553: the "small cost" of Fig. 4a


def test_simulate_wealth_shape():
    set_seed(0)
    w = simulate_wealth(
        FeedForwardHedger(setup().option), setup(), 100, torch.Generator().manual_seed(0)
    )
    assert w.shape == (100,)


@pytest.mark.parametrize("kind", ["european", "lookback"])
def test_training_lowers_the_loss(kind):
    """A short run (dev size) must improve on its starting loss, judged on held-out paths."""
    s = setup(kind=kind)
    set_seed(0)
    hedger = FeedForwardHedger(s.option)
    before = evaluate(hedger, s, 5000, 4, torch.Generator().manual_seed(99))
    history = train(hedger, s, 5000, 60, generator=torch.Generator().manual_seed(1))
    after = evaluate(hedger, s, 5000, 4, torch.Generator().manual_seed(99))
    assert len(history) == 60
    assert after.loss < before.loss
    assert after.price < before.price


def test_training_is_reproducible_with_a_seed():
    def run():
        set_seed(3)
        hedger = FeedForwardHedger(setup().option)
        return train(hedger, setup(), 2000, 5, generator=torch.Generator().manual_seed(3))

    assert run() == run()


def test_evaluation_matches_the_papers_definitions():
    set_seed(0)
    ev = evaluate(
        FeedForwardHedger(setup().option), setup(), 3000, 5, torch.Generator().manual_seed(0)
    )
    assert ev.utility == -ev.loss
    # the price of each batch is log(loss); the mean price is close to log(mean loss)
    assert ev.price == pytest.approx(math.log(ev.loss), abs=5 * ev.price_std + 1e-9)
    assert ev.loss > 1.0  # selling an option without a premium: wealth is negative on average
