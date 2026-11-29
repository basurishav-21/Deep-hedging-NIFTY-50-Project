"""Step 1.4: look up which market rule (tax, charge, lot size, expiry day) applied on a date."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RULES = Path(__file__).resolve().parents[3] / "configs" / "market_rules.yaml"


def load_rules(path: str | Path = DEFAULT_RULES) -> dict[str, list[dict[str, Any]]]:
    with Path(path).open(encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    for name, periods in rules.items():
        dates = [p["from"] for p in periods]
        if dates != sorted(dates):
            raise ValueError(f"{name}: periods must be in date order")
    return rules


def rule_on(rules: dict, name: str, day: dt.date) -> Any:
    """Value of rule ``name`` in force on ``day`` (the latest period starting on or before it)."""
    current = None
    for period in rules[name]:
        if period["from"] <= day:
            current = period["value"]
        else:
            break
    if current is None:
        raise ValueError(f"no {name} rule in force on {day}")
    return current
