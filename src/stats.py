"""Group comparisons. One network = one sample."""
from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu


def mann_whitney(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test: (U of a, p). Exact unless there are ties."""
    has_ties = len(np.unique(np.concatenate([a, b]))) < len(a) + len(b)
    result = mannwhitneyu(a, b, alternative="two-sided",
                          method="asymptotic" if has_ties else "exact")
    return float(result.statistic), float(result.pvalue)


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p values: smallest p times m, next times m-1, and so on."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running_max, 1.0)
    return adjusted.tolist()


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b) over all pairs. +1: every a is above every b."""
    return float(np.sign(np.asarray(a)[:, None] - np.asarray(b)[None, :]).mean())


def bootstrap_delta(a: np.ndarray, b: np.ndarray, n_samples: int, seed: int,
                    level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for Cliff's delta. Networks are resampled.

    If the groups do not overlap at all, every resample gives +1 (or -1) and the
    interval has zero width. That is a limit of the bootstrap, not certainty.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    deltas = [cliffs_delta(rng.choice(a, len(a)), rng.choice(b, len(b)))
              for _ in range(n_samples)]
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(deltas, [tail, 100 - tail])
    return float(low), float(high)
