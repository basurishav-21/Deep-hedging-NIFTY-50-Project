"""Phase 5 tests: network inputs (Section 5), MLP (Eq. 8), feed-forward hedger (Eq. 9)."""

import pytest
import torch

from ndh.greeks import european_call_delta
from ndh.hedgers import FeedForwardHedger, MultiLayerPerceptron
from ndh.market import make_time_grid, simulate_gbm
from ndh.options import OptionSpec

GRID = make_time_grid(30)
SIGMA = 0.2
EURO = OptionSpec("european", 1.0)
LOOK = OptionSpec("lookback", 1.03)


def prices(n=64, seed=0):
    return simulate_gbm(n, SIGMA, GRID, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- inputs I_t (Section 5)


def test_european_features_are_log_moneyness_time_and_vol():
    s = prices()
    f = EURO.features(s, GRID, SIGMA)
    assert f.shape == (64, 30, 3)
    assert torch.allclose(f[..., 0], torch.log(s[:, :-1] / 1.0))
    assert torch.allclose(f[0, :, 1], GRID.time_to_maturity[:-1].float())
    assert torch.all(f[..., 2] == SIGMA)


def test_lookback_features_add_running_max_of_log_moneyness():
    s = prices()
    f = LOOK.features(s, GRID, SIGMA)
    assert f.shape == (64, 30, 4)
    lm = torch.log(s[:, :-1] / 1.03)
    assert torch.allclose(f[..., 3], torch.cummax(lm, dim=1).values)
    assert torch.all(f[..., 3] >= f[..., 0])


def test_option_delta_matches_greeks():
    s = prices()
    expected = european_call_delta(s[:, :-1], GRID.time_to_maturity[:-1].float(), SIGMA, 1.0)
    assert torch.allclose(EURO.delta(s, GRID, SIGMA), expected)
    assert LOOK.delta(s, GRID, SIGMA).shape == (64, 30)


def test_unknown_option_kind_raises():
    with pytest.raises(ValueError):
        OptionSpec("barrier", 1.0)


# ---------------------------------------------------------------- Eq. (8)


def test_mlp_has_four_hidden_layers_of_32():
    mlp = MultiLayerPerceptron(4, 1)
    linears = [m for m in mlp if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (4, 32),
        (32, 32),
        (32, 32),
        (32, 32),
        (32, 1),
    ]
    assert sum(isinstance(m, torch.nn.ReLU) for m in mlp) == 4
    assert sum(p.numel() for p in mlp.parameters()) == 160 + 3 * 1056 + 33


# ---------------------------------------------------------------- Eq. (9)


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_feedforward_output_is_delta_plus_a_bounded_correction(option):
    torch.manual_seed(0)
    s = prices()
    h = FeedForwardHedger(option)(s, GRID, SIGMA)
    assert h.shape == (64, 30)
    gap = h - option.delta(s, GRID, SIGMA)
    assert torch.all(gap.abs() < 1.0)  # tanh keeps the correction inside (-1, 1)


def test_feedforward_uses_the_previous_holding():
    """Eq. (9): the input includes delta_t (one input more than I_t)."""
    hedger = FeedForwardHedger(EURO)
    assert hedger.mlp[0].in_features == EURO.n_features + 1


@pytest.mark.parametrize("option", [EURO, LOOK])
def test_feedforward_is_causal(option):
    """The holding chosen at t_i must not depend on prices after t_i."""
    torch.manual_seed(0)
    hedger = FeedForwardHedger(option)
    s = prices()
    i = 12
    shocked = s.clone()
    shocked[:, i + 1 :] *= 1.3  # change only the future
    with torch.no_grad():
        a, b = hedger(s, GRID, SIGMA), hedger(shocked, GRID, SIGMA)
    assert torch.allclose(a[:, : i + 1], b[:, : i + 1])
    assert not torch.allclose(a[:, i + 1 :], b[:, i + 1 :])


def test_feedforward_gradients_reach_every_parameter():
    torch.manual_seed(0)
    hedger = FeedForwardHedger(EURO)
    hedger(prices(), GRID, SIGMA).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in hedger.parameters())
