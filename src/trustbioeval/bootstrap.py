"""Bootstrap confidence intervals.

docs/SPEC.md non-negotiable 3: no metric without a confidence interval.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Callable


def bootstrap_ci(
    statistic: Callable[..., float],
    *arrays: NDArray[Any],
    n_bootstrap: int = 1000,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute a bootstrap confidence interval for a statistic.

    Parameters
    ----------
    statistic : Callable
        A function that takes the arrays as positional arguments and returns a scalar.
    *arrays : NDArray
        The data arrays to resample.  All arrays must have the same length.
    n_bootstrap : int
        Number of bootstrap resamples.
    seed : int
        Random seed for reproducibility.
    alpha : float
        Significance level.  Returns a (1-alpha) CI.

    Returns
    -------
    (ci_low, ci_high) : tuple[float, float]
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        resampled = [arr[indices] for arr in arrays]
        stats[i] = statistic(*resampled)
    ci_low = float(np.percentile(stats, 100 * alpha / 2))
    ci_high = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return (ci_low, ci_high)
