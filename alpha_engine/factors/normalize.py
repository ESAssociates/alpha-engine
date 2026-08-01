"""Cross-sectional normalization: raw factor values -> 0-100 scores.

Percentile ranks are used instead of z-scores deliberately: crypto factor
distributions are heavy-tailed and regime-dependent, and ranks are robust
to both. A score of 87 always means "better than 87% of the universe
right now" regardless of the raw distribution's shape.
"""

from __future__ import annotations

import math


def percentile_scores(
    raw: dict[str, float], higher_is_better: bool = True
) -> dict[str, float]:
    """Map raw values to 0-100 cross-sectional percentile scores.

    Assets with NaN raw values are excluded from the result (not scored
    as zero — absence of evidence is not negative evidence).

    Args:
        raw: symbol -> raw factor value.
        higher_is_better: If False, ranking is inverted.

    Returns:
        symbol -> score in [0, 100]. Single-asset input scores 50.
    """
    valid = {s: v for s, v in raw.items() if not math.isnan(v)}
    n = len(valid)
    if n == 0:
        return {}
    if n == 1:
        return {next(iter(valid)): 50.0}

    ordered = sorted(valid.items(), key=lambda kv: kv[1], reverse=not higher_is_better)
    # Average ranks for ties so equal raw values get equal scores.
    scores: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j) / 2  # 0-based
        score = avg_rank / (n - 1) * 100.0
        for k in range(i, j + 1):
            scores[ordered[k][0]] = score
        i = j + 1
    return scores
