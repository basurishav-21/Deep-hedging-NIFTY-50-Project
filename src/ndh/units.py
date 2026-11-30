"""Phase 11: from normalised units to rupees per lot (decision 4).

Everything is computed with the price at the start of a hedge set to 1 (S_0 = 1), as in the
paper. A normalised amount x means "x times the NIFTY level at the start". For one lot:

    rupees per lot = x * NIFTY level at the start * lot size (units of the index per contract)

Example: x = 0.0221 (a one-month at-the-money call), level 24,000, lot 75
-> 0.0221 * 24,000 * 75 = Rs 39,780 per lot.

The lot size changes over time (configs/market_rules.yaml), so each window uses its own.
"""

from __future__ import annotations

import numpy as np


def to_rupees_per_lot(value, level, lot_size):
    """Normalised amount(s) -> rupees per lot; works on numbers, NumPy arrays and pandas columns."""
    return np.asarray(value, dtype=float) * np.asarray(level, dtype=float) * np.asarray(lot_size)


def to_rupees_per_unit(value, level):
    """Normalised amount(s) -> rupees per one unit of the index (useful when lot sizes differ)."""
    return np.asarray(value, dtype=float) * np.asarray(level, dtype=float)
