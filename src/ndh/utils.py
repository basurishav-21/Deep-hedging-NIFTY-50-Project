"""Small helpers shared by every experiment: reproducible seeds and device choice."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator we use, so a run gives identical numbers each time.

    The paper reports five runs with different seeds (Fig. 2 caption); we fix those seeds
    so anyone re-running the code gets our exact results.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA devices when present


def get_device(name: str = "auto") -> torch.device:
    """Return the compute device: ``"auto"`` picks an NVIDIA GPU when one exists, else the CPU."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
