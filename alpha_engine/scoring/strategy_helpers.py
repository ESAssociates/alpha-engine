"""Pure scoring math, separated for direct unit testing."""

from __future__ import annotations


def weighted_composite(
    factor_scores: dict[str, float], weights: dict[str, float]
) -> float:
    """Weighted average of factor scores, renormalized over present factors.

    An asset missing a factor (insufficient history for that computation)
    is scored on the factors it HAS, with their weights rescaled to sum
    to one — so composites stay comparable across assets.

    Args:
        factor_scores: factor name -> 0-100 score (only present factors).
        weights: configured weight per factor name.

    Returns:
        Composite in [0, 100]. Factors without a configured weight are
        ignored; if nothing overlaps, returns 0.
    """
    total_weight = 0.0
    total = 0.0
    for name, score in factor_scores.items():
        w = weights.get(name, 0.0)
        total += w * score
        total_weight += w
    return total / total_weight if total_weight > 0 else 0.0
