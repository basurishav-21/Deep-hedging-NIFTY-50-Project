"""Phase 0 tests: configs load correctly and seeding makes runs reproducible."""

from pathlib import Path

import torch

from ndh.config import load_config
from ndh.utils import get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_base_config_has_paper_settings():
    cfg = load_config(CONFIGS / "base.yaml")
    assert cfg["market"]["sigma"] == 0.2
    assert cfg["market"]["maturity_days"] == 30
    assert cfg["risk"]["lam"] == 1.0
    assert cfg["model"] == {"n_layers": 4, "n_units": 32, "clamp_slope": 0.0}
    assert cfg["training"]["n_paths"] == 50000
    assert cfg["training"]["n_iterations"] == 1000
    assert cfg["seeds"] == [0, 1, 2, 3, 4]


def test_dev_config_inherits_and_overrides():
    cfg = load_config(CONFIGS / "dev.yaml")
    assert "base" not in cfg
    assert cfg["training"]["n_paths"] == 5000  # overridden
    assert cfg["training"]["lr"] == 0.001  # inherited from base
    assert cfg["market"]["sigma"] == 0.2  # untouched section inherited whole


def test_set_seed_reproduces_random_numbers():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_get_device_cpu():
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in {"cpu", "cuda"}
