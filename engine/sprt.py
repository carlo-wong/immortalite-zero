"""Sequential Probability Ratio Test (SPRT) for strength gates.

Uses Fishtest-style Gaussian GSPRT (github.com/official-stockfish/fishtest) on
either per-game W/D/L trinomial outcomes or color-reversed opening-pair
pentanomial outcomes (LL, LD, WL+DD, WD, WW). Pentanomial scoring cancels out
unbalanced-opening variance across paired games and tightens confidence
intervals on the same game count.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Iterable, Mapping

# Shared defaults for auto and manual gates.
ELO0 = 0.0
ELO1 = 25.0
ALPHA = 0.05
BETA = 0.05

# Two-sided z for the reported Elo confidence interval (95% by default).
CONFIDENCE = 0.95

_NORM = NormalDist()
_RESULT_POINTS = {"W": 1.0, "D": 0.5, "L": 0.0}


def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(score: float) -> float:
    """Inverse of elo_to_score: logistic Elo for a [0,1] score."""
    if score <= 0.0:
        return -float("inf")
    if score >= 1.0:
        return float("inf")
    return -400.0 * math.log10(1.0 / score - 1.0)


def sprt_bounds(alpha: float = ALPHA, beta: float = BETA) -> tuple[float, float]:
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    return lower, upper


def _score_mean_var(wins: int, draws: int, losses: int) -> tuple[int, float, float]:
    """Return (n, mean_score, empirical_variance) for a W/D/L trinomial."""
    n = wins + draws + losses
    if n == 0:
        return 0, 0.0, 0.0
    total_score = wins + 0.5 * draws
    mean = total_score / n
    var = (
        wins * (1.0 - mean) ** 2
        + draws * (0.5 - mean) ** 2
        + losses * (0.0 - mean) ** 2
    ) / n
    return n, mean, var


def sprt_llr(
    wins: int,
    draws: int,
    losses: int,
    elo0: float = ELO0,
    elo1: float = ELO1,
) -> float:
    """Fishtest-style Gaussian GSPRT log-likelihood ratio.

    LLR = n / (2 * var) * [ (mean - mu0)^2 - (mean - mu1)^2 ]

    where mean is the empirical score, var its empirical variance, and
    mu0/mu1 are the scores implied by elo0/elo1. Positive LLR favours H1
    (candidate is elo1 stronger); it crosses the upper bound to accept and
    the lower bound to reject.
    """
    n, mean, var = _score_mean_var(wins, draws, losses)
    if n == 0:
        return 0.0

    mu0 = elo_to_score(elo0)
    mu1 = elo_to_score(elo1)

    if var < 1e-12:
        # Empirical variance vanishes when all scores are identical; use a
        # Bernoulli-style floor so decisive runs still accumulate LLR.
        var = max(mu0 * (1.0 - mu0), mu1 * (1.0 - mu1), 0.01)

    return n / (2.0 * var) * ((mean - mu0) ** 2 - (mean - mu1) ** 2)


def sprt_elo(
    wins: int,
    draws: int,
    losses: int,
    confidence: float = CONFIDENCE,
) -> tuple[float, float, float, float]:
    """Logistic Elo estimate with a confidence interval and LOS.

    Returns (elo, elo_lower, elo_upper, los):
      - elo: point estimate of the candidate's Elo advantage.
      - elo_lower / elo_upper: two-sided ``confidence`` interval (95% default),
        so elo_lower is the improvement we are (100*confidence)% sure exceeds.
      - los: likelihood of superiority, P(elo > 0), normal approximation.
    """
    n, mean, var = _score_mean_var(wins, draws, losses)
    if n == 0:
        return 0.0, float("nan"), float("nan"), 0.5

    se = math.sqrt(var / n) if var > 0.0 else 0.0
    elo = score_to_elo(mean)

    if se == 0.0:
        los = 1.0 if mean > 0.5 else 0.0 if mean < 0.5 else 0.5
        return elo, elo, elo, los

    z = _NORM.inv_cdf(0.5 + confidence / 2.0)
    lower_score = min(max(mean - z * se, 0.0), 1.0)
    upper_score = min(max(mean + z * se, 0.0), 1.0)
    los = _NORM.cdf((mean - 0.5) / se)
    return elo, score_to_elo(lower_score), score_to_elo(upper_score), los


def sprt_decision(llr: float, lower: float, upper: float) -> str:
    if llr >= upper:
        return "accept"
    if llr <= lower:
        return "reject"
    return "continue"


def sprt_verdict_label(decision: str) -> str:
    if decision == "accept":
        return "PASS"
    if decision == "reject":
        return "FAIL"
    return "INCONCLUSIVE"


def pentanomial_counts(
    openings: Iterable[Mapping[str, object]] | None,
) -> tuple[int, int, int, int, int]:
    """Count complete color-reversed opening pair outcomes ``(LL, LD, WL_DD, WD, WW)``.

    Games are scheduled as ``pair_idx = game_idx // 2`` with ``a_is_white``
    taking both ``1`` (White) and ``0`` (Black). Incomplete pairs are skipped.
    """
    if not openings:
        return (0, 0, 0, 0, 0)
    by_pair: dict[int, dict[int, str]] = {}
    for row in openings:
        result = str(row.get("result", ""))
        if result not in _RESULT_POINTS:
            continue
        idx = int(row["game_idx"])  # type: ignore[arg-type]
        color = int(row["a_is_white"])  # type: ignore[arg-type]
        by_pair.setdefault(idx // 2, {})[color] = result

    counts = [0, 0, 0, 0, 0]
    for colors in by_pair.values():
        if 0 not in colors or 1 not in colors:
            continue
        # Pair total in {0.0, 0.5, 1.0, 1.5, 2.0} -> bucket index in {0, 1, 2, 3, 4}.
        bucket = int(round((_RESULT_POINTS[colors[1]] + _RESULT_POINTS[colors[0]]) * 2.0))
        counts[bucket] += 1
    return (counts[0], counts[1], counts[2], counts[3], counts[4])


def _pentanomial_mean_var(
    penta: tuple[int, int, int, int, int],
) -> tuple[int, float, float]:
    """Return ``(n_pairs, mean_score, empirical_pair_variance)`` for pentanomial counts.

    Each pair's per-game mean score lies in ``{0.0, 0.25, 0.5, 0.75, 1.0}``.
    """
    m = sum(penta)
    if m <= 0:
        return 0, 0.0, 0.0
    mean = sum(c * (k * 0.25) for k, c in enumerate(penta)) / m
    var = sum(c * ((k * 0.25) - mean) ** 2 for k, c in enumerate(penta)) / m
    return m, mean, var


def sprt_llr_pentanomial(
    penta: tuple[int, int, int, int, int],
    elo0: float = ELO0,
    elo1: float = ELO1,
) -> float:
    """Fishtest-style pentanomial Gaussian GSPRT log-likelihood ratio."""
    m, mean, var = _pentanomial_mean_var(penta)
    if m == 0:
        return 0.0
    mu0 = elo_to_score(elo0)
    mu1 = elo_to_score(elo1)
    if var < 1e-12:
        # Pair mean averages two games, so independent Bernoulli floor is var_game / 2.
        var = max(mu0 * (1.0 - mu0) * 0.5, mu1 * (1.0 - mu1) * 0.5, 0.005)
    return m / (2.0 * var) * ((mean - mu0) ** 2 - (mean - mu1) ** 2)


def sprt_elo_pentanomial(
    penta: tuple[int, int, int, int, int],
    confidence: float = CONFIDENCE,
) -> tuple[float, float, float, float]:
    """Logistic Elo, two-sided CI, and LOS using Fishtest pentanomial pair variance."""
    m, mean, var = _pentanomial_mean_var(penta)
    if m == 0:
        return 0.0, float("nan"), float("nan"), 0.5

    se = math.sqrt(var / m) if var > 0.0 else 0.0
    elo = score_to_elo(mean)

    if se == 0.0:
        los = 1.0 if mean > 0.5 else 0.0 if mean < 0.5 else 0.5
        return elo, elo, elo, los

    z = _NORM.inv_cdf(0.5 + confidence / 2.0)
    lower_score = min(max(mean - z * se, 0.0), 1.0)
    upper_score = min(max(mean + z * se, 0.0), 1.0)
    los = _NORM.cdf((mean - 0.5) / se)
    return elo, score_to_elo(lower_score), score_to_elo(upper_score), los


def _usable_pentanomial(
    wins: int,
    draws: int,
    losses: int,
    openings: Iterable[Mapping[str, object]] | None,
) -> tuple[int, int, int, int, int] | None:
    """Return pentanomial counts when at least 2 complete pairs cover every game."""
    if not openings:
        return None
    penta = pentanomial_counts(openings)
    m = sum(penta)
    n = wins + draws + losses
    if m >= 2 and 2 * m == n:
        return penta
    return None


def match_sprt_llr(
    wins: int,
    draws: int,
    losses: int,
    openings: Iterable[Mapping[str, object]] | None = None,
    elo0: float = ELO0,
    elo1: float = ELO1,
) -> float:
    """Pentanomial GSPRT LLR for complete paired matches; trinomial fallback otherwise."""
    penta = _usable_pentanomial(wins, draws, losses, openings)
    if penta is not None:
        return sprt_llr_pentanomial(penta, elo0=elo0, elo1=elo1)
    return sprt_llr(wins, draws, losses, elo0=elo0, elo1=elo1)


def match_sprt_elo(
    wins: int,
    draws: int,
    losses: int,
    openings: Iterable[Mapping[str, object]] | None = None,
    confidence: float = CONFIDENCE,
) -> tuple[float, float, float, float]:
    """Pentanomial Elo/CI/LOS for complete paired matches; trinomial fallback otherwise."""
    penta = _usable_pentanomial(wins, draws, losses, openings)
    if penta is not None:
        return sprt_elo_pentanomial(penta, confidence=confidence)
    return sprt_elo(wins, draws, losses, confidence=confidence)
