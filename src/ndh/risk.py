"""Paper Section 2.2: criteria.

* Definition 2.3: utility (non-decreasing, concave).
* Definition 2.4, Eq. (3): the optimized certainty equivalent (OCE)
  rho_u(X) = inf_w { w - E[u(X + w)] }.
* Proposition 2.5: the OCE is a convex risk measure (tested in tests/test_risk.py).
* Example 2.6: exponential utility and the entropic risk measure
  rho(X) = (1 / lambda) log E[exp(-lambda X)].

A note on Example 2.6 (recorded in docs/03-risk.md): plugging the paper's utility
u(x) = -exp(-lambda x) into Eq. (3) gives the entropic risk measure PLUS the constant
(1 + log lambda) / lambda. The OCE equals the entropic risk measure exactly when the
utility is normalised so that u(0) = 0 and u'(0) = 1, as Ben-Tal and Teboulle (2007) assume:
u(x) = (1 - exp(-lambda x)) / lambda. The constant cancels in every price (Eq. 7) and does
not change the optimal hedge, so the paper's results are unaffected.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from scipy.optimize import minimize_scalar

Utility = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------------------
# Definition 2.3 and Example 2.6: exponential utility
# --------------------------------------------------------------------------------------


def exponential_utility(x, lam: float = 1.0):
    """Example 2.6 as printed: u(x) = -exp(-lambda x). Works on tensors and arrays."""
    return -torch.exp(-lam * x) if isinstance(x, torch.Tensor) else -np.exp(-lam * x)


def normalised_exponential_utility(x, lam: float = 1.0):
    """The same preferences, normalised so u(0) = 0 and u'(0) = 1: (1 - exp(-lambda x)) / lambda."""
    if isinstance(x, torch.Tensor):
        return (1.0 - torch.exp(-lam * x)) / lam
    return (1.0 - np.exp(-lam * x)) / lam


# --------------------------------------------------------------------------------------
# Definition 2.4, Eq. (3): optimized certainty equivalent
# --------------------------------------------------------------------------------------


def optimized_certainty_equivalent(x, utility: Utility) -> float:
    """Eq. (3): rho_u(X) = inf over w of { w - E[u(X + w)] }, by direct 1-D minimisation.

    This general version works for any utility. It is used to check the closed-form
    entropic risk measure (Example 2.6) and the properties of Proposition 2.5; training
    uses the fast closed form :func:`entropic_risk`.

    Args:
        x: samples of the random variable X (1-D tensor or array), e.g. final wealths.
        utility: a non-decreasing concave function u, applied elementwise to arrays.
    """
    samples = np.asarray(x.detach().cpu() if isinstance(x, torch.Tensor) else x, dtype=np.float64)

    def objective(w: float) -> float:
        return w - float(np.mean(utility(samples + w)))

    result = minimize_scalar(objective, method="brent", tol=1e-12)
    if not result.success:
        raise RuntimeError(f"OCE minimisation failed: {result.message}")
    return float(result.fun)


# --------------------------------------------------------------------------------------
# Example 2.6: entropic risk measure (the closed form used everywhere else)
# --------------------------------------------------------------------------------------


def entropic_risk(x: torch.Tensor, lam: float = 1.0, dim: int = 0) -> torch.Tensor:
    """Example 2.6: rho(X) = (1 / lambda) log E[exp(-lambda X)].

    Computed with log-sum-exp, so very large losses cannot overflow, and fully
    differentiable, so it can be used as a training objective.

    Args:
        x: samples of X along ``dim`` (e.g. final wealth of each Monte Carlo path).
        lam: risk-aversion coefficient lambda > 0 (the paper uses 1).
    """
    if lam <= 0:
        raise ValueError("lambda must be positive")
    n = x.shape[dim]
    return (torch.logsumexp(-lam * x, dim=dim) - math.log(n)) / lam


def expected_exponential_loss(x: torch.Tensor, lam: float = 1.0, dim: int = 0) -> torch.Tensor:
    """E[exp(-lambda X)]: the negative of the expected utility.

    This is the "Loss" plotted in the paper's Figures 4 and 6 (about 1.0223), and minus the
    "utility" in Tables B1 and B3 (about -1.0223).
    """
    return torch.exp(-lam * x).mean(dim=dim)


def loss_to_entropic(loss: float, lam: float = 1.0) -> float:
    """Convert a table/figure loss E[exp(-lambda X)] into entropic risk: log(loss) / lambda."""
    return math.log(loss) / lam
