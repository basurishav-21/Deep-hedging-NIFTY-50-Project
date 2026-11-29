"""Experiment configuration.

Every experiment is described by one YAML file in ``configs/``. A file may name a
``base`` file; its values are loaded first and then overridden key by key. This keeps
the paper's settings in one place (``configs/base.yaml``) and makes every variation a
small, readable diff.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated with ``override``; nested dictionaries are merged, not replaced."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def cost_grid(cfg: dict[str, Any]) -> list[float]:
    """Section 5: c = 0 and c = exp(k) for k = log_min, log_min + log_step, ..., log_max.

    With the paper's settings (-10.00 to -5.00 in steps of 0.25) this gives 22 costs,
    from 0 and 4.54e-5 up to 6.74e-3, matching the first column of Tables B1-B4.
    A config may instead give ``costs: {values: [...]}``, used as is.
    """
    c = cfg["costs"]
    if "values" in c:  # an explicit list (e.g. NIFTY's real cost in each tax period)
        return [float(v) for v in c["values"]]
    n = round((c["log_max"] - c["log_min"]) / c["log_step"]) + 1
    costs = [math.exp(c["log_min"] + i * c["log_step"]) for i in range(n)]
    return ([0.0] if c.get("include_zero", True) else []) + costs


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving its optional ``base`` file (relative to the same folder)."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", None)
    if base_name is None:
        return cfg
    base_cfg = load_config(path.parent / base_name)
    return _deep_merge(base_cfg, cfg)
