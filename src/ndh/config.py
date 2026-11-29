"""Experiment configuration.

Every experiment is described by one YAML file in ``configs/``. A file may name a
``base`` file; its values are loaded first and then overridden key by key. This keeps
the paper's settings in one place (``configs/base.yaml``) and makes every variation a
small, readable diff.
"""

from __future__ import annotations

import copy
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
