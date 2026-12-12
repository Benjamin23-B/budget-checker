"""Deterministic statistical uncertainty, proportion testing, and sample adequacy.

Provides Wilson score confidence intervals for bounded proportions, two-proportion
hypothesis tests (z-test for large samples, Fisher's exact test for small samples),
sample adequacy assessment, and explicit separation between statistical significance
and practical significance.

Important domain rules:
- Wilson confidence intervals apply ONLY to binomial proportions (rates in [0, 1],
  such as CTR, conversion rate, or secondary complaint/bounce rates).
- NEVER apply proportion confidence intervals to cost, spend, or currency metrics
  (e.g., cost_per_outcome, CPC, CPM, net_value).
- Statistical significance (p < alpha) is distinct from practical significance
  (effect size large enough to matter operationally).
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel
from scipy.stats import fisher_exact, norm


AdequacyLevel = Literal["adequate", "small_sample", "incomplete", "unavailable"]
ProportionTestMethod = Literal["two_proportion_z", "fisher_exact", "unavailable"]

_COST_UNITS = frozenset({"usd", "$", "currency", "dollars"})
_COST_METRIC_KEYWORDS = (
    "cost",
    "spend",
    "cpa",
    "cpc",
    "cpm",
    "net_value",
    "revenue",
    "budget",
    "price",
)


class WilsonInterval(BaseModel):
    """Wilson score confidence interval for a binomial proportion."""

    successes: int
    sample_size: int
    confidence: float
    point_estimate: Optional[float] = None
    lower: Optional[float] = None
    upper: Optional[float] = None
    point_estimate_pct: Optional[float] = None
    lower_pct: Optional[float] = None
    upper_pct: Optional[float] = None


class PracticalSignificanceResult(BaseModel):
    """Assessment of whether an observed difference is practically meaningful."""

    abs_difference: Optional[float] = None
    relative_difference: Optional[float] = None
    min_practical_diff: float
    min_relative_diff: Optional[float] = None
    is_practically_significant: Optional[bool] = None
    note: str


class TwoProportionResult(BaseModel):
    """Result of comparing two independent binomial proportions."""

    k1: int
    n1: int
    k2: int
    n2: int
    alpha: float
    p1: Optional[float] = None
    p2: Optional[float] = None
    difference: Optional[float] = None
    difference_pct_points: Optional[float] = None
    relative_difference: Optional[float] = None
    z_statistic: Optional[float] = None
    p_value: Optional[float] = None
    test_method: ProportionTestMethod
    is_significant: bool
    is_statistically_significant: bool
    is_practically_significant: Optional[bool] = None
    significance_summary: str
    ci_group1: WilsonInterval
    ci_group2: WilsonInterval


class SampleAdequacyResult(BaseModel):
    """Sample adequacy assessment with warning note when caution is warranted."""

    level: AdequacyLevel
    sample_size: Optional[int] = None
    is_confirmed: bool
    is_partial_window: bool
    is_adequate: bool
    warning: Optional[str] = None


def validate_proportion_metric(metric_name: str, unit: str = "") -> None:
    """Guard against applying binomial proportion CIs to cost/currency metrics.

    Raises ``ValueError`` if ``unit`` or ``metric_name`` indicates a cost,
    currency, or unbounded value metric rather than a proportion.
    """
    unit_norm = unit.strip().lower()
    name_norm = metric_name.strip().lower()
    if unit_norm in _COST_UNITS:
        raise ValueError(
            f"Cannot apply proportion confidence intervals to cost/currency metric "
            f"{metric_name!r} (unit={unit!r})."
        )
    if any(kw in name_norm for kw in _COST_METRIC_KEYWORDS):
        raise ValueError(
            f"Cannot apply proportion confidence intervals to cost/value metric "
            f"{metric_name!r}; Wilson CIs apply only to bounded proportions."
        )


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> WilsonInterval:
    """Compute the Wilson score confidence interval for a binomial proportion.

    Handles ``total == 0`` safely by returning ``None`` for bounds and
    point estimates. Never rounds intermediate values.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total!r}")
    if successes < 0 or successes > total:
        raise ValueError(
            f"successes must satisfy 0 <= successes <= total, got {successes!r} / {total!r}"
        )

    if total == 0:
        return WilsonInterval(
            successes=0,
            sample_size=0,
            confidence=confidence,
            point_estimate=None,
            lower=None,
            upper=None,
            point_estimate_pct=None,
            lower_pct=None,
            upper_pct=None,
        )

    p_hat = successes / total
    z = float(norm.ppf(0.5 + confidence / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    ) / denom

    lower = 0.0 if successes == 0 else max(0.0, center - half_width)
    upper = 1.0 if successes == total else min(1.0, center + half_width)

    return WilsonInterval(
        successes=successes,
        sample_size=total,
        confidence=confidence,
        point_estimate=p_hat,
        lower=lower,
        upper=upper,
        point_estimate_pct=p_hat * 100.0,
        lower_pct=lower * 100.0,
        upper_pct=upper * 100.0,
    )


def assess_practical_significance(
    abs_difference: Optional[float],
    min_practical_diff: float = 0.01,
    relative_difference: Optional[float] = None,
    min_relative_diff: Optional[float] = None,
) -> PracticalSignificanceResult:
    """Evaluate practical significance separately from statistical significance.

    ``abs_difference`` is the unsigned or signed difference in proportions
    (0-1 scale); ``min_practical_diff`` defaults to 0.01 (1 percentage point).
    """
    if min_practical_diff < 0.0:
        raise ValueError(
            f"min_practical_diff must be >= 0, got {min_practical_diff!r}"
        )
    if min_relative_diff is not None and min_relative_diff < 0.0:
        raise ValueError(
            f"min_relative_diff must be >= 0, got {min_relative_diff!r}"
        )

    if abs_difference is None:
        return PracticalSignificanceResult(
            abs_difference=None,
            relative_difference=relative_difference,
            min_practical_diff=min_practical_diff,
            min_relative_diff=min_relative_diff,
            is_practically_significant=None,
            note="Effect size unavailable; practical significance cannot be assessed.",
        )

    meets_abs = abs(abs_difference) >= min_practical_diff
    if min_relative_diff is not None:
        if relative_difference is None:
            meets_rel = False
        else:
            meets_rel = abs(relative_difference) >= min_relative_diff
        practical = meets_abs and meets_rel
    else:
        practical = meets_abs

    pct_pts = abs(abs_difference) * 100.0
    thresh_pts = min_practical_diff * 100.0
    if practical:
        note = (
            f"Practically meaningful difference ({pct_pts:.2f} pp >= "
            f"{thresh_pts:.2f} pp threshold)."
        )
    else:
        note = (
            f"Difference ({pct_pts:.2f} pp) is below the practical threshold "
            f"({thresh_pts:.2f} pp)."
        )

    return PracticalSignificanceResult(
        abs_difference=abs_difference,
        relative_difference=relative_difference,
        min_practical_diff=min_practical_diff,
        min_relative_diff=min_relative_diff,
        is_practically_significant=practical,
        note=note,
    )


def two_proportion_comparison(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    alpha: float = 0.05,
    min_practical_diff: Optional[float] = None,
    confidence: float = 0.95,
) -> TwoProportionResult:
    """Compare two independent proportions ``p1 = k1/n1`` and ``p2 = k2/n2``.

    Uses a two-sided pooled z-test when both samples have ``n >= 30`` and all
    expected cell counts under the null are ``>= 5``; otherwise falls back to
    two-sided Fisher's exact test. Always computes ``z_statistic`` when
    ``n1 > 0`` and ``n2 > 0``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if n1 < 0 or n2 < 0:
        raise ValueError(f"Sample sizes must be >= 0, got n1={n1!r}, n2={n2!r}")
    if k1 < 0 or k1 > n1:
        raise ValueError(f"k1 must satisfy 0 <= k1 <= n1, got {k1!r} / {n1!r}")
    if k2 < 0 or k2 > n2:
        raise ValueError(f"k2 must satisfy 0 <= k2 <= n2, got {k2!r} / {n2!r}")

    ci1 = wilson_confidence_interval(k1, n1, confidence=confidence)
    ci2 = wilson_confidence_interval(k2, n2, confidence=confidence)

    if n1 == 0 or n2 == 0:
        return TwoProportionResult(
            k1=k1,
            n1=n1,
            k2=k2,
            n2=n2,
            alpha=alpha,
            p1=ci1.point_estimate,
            p2=ci2.point_estimate,
            difference=None,
            difference_pct_points=None,
            relative_difference=None,
            z_statistic=None,
            p_value=None,
            test_method="unavailable",
            is_significant=False,
            is_statistically_significant=False,
            is_practically_significant=None,
            significance_summary=(
                "Comparison unavailable because at least one group has sample size 0."
            ),
            ci_group1=ci1,
            ci_group2=ci2,
        )

    p1 = k1 / n1
    p2 = k2 / n2
    diff = p1 - p2
    rel_diff = ((p1 - p2) / p2) if p2 > 0.0 else None

    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z_stat = (diff / se) if se > 0.0 else 0.0

    expected_cells = (
        n1 * p_pool,
        n1 * (1.0 - p_pool),
        n2 * p_pool,
        n2 * (1.0 - p_pool),
    )
    use_fisher = n1 < 30 or n2 < 30 or min(expected_cells) < 5.0

    if use_fisher:
        _, raw_p = fisher_exact(
            [[k1, n1 - k1], [k2, n2 - k2]],
            alternative="two-sided",
        )
        p_value = float(raw_p)
        method: ProportionTestMethod = "fisher_exact"
    else:
        p_value = float(2.0 * norm.sf(abs(z_stat))) if se > 0.0 else 1.0
        method = "two_proportion_z"

    stat_sig = p_value < alpha

    prac_sig: Optional[bool] = None
    prac_clause = ""
    if min_practical_diff is not None:
        prac = assess_practical_significance(
            abs_difference=diff,
            min_practical_diff=min_practical_diff,
            relative_difference=rel_diff,
        )
        prac_sig = prac.is_practically_significant
        prac_clause = f" {prac.note}"

    if stat_sig:
        summary = (
            f"Statistically significant difference via {method} "
            f"(p={p_value:.4g} < alpha={alpha}, diff={diff * 100.0:+.2f} pp)."
            f"{prac_clause}"
        )
    else:
        summary = (
            f"Not statistically significant via {method} "
            f"(p={p_value:.4g} >= alpha={alpha}, diff={diff * 100.0:+.2f} pp)."
            f"{prac_clause}"
        )

    return TwoProportionResult(
        k1=k1,
        n1=n1,
        k2=k2,
        n2=n2,
        alpha=alpha,
        p1=p1,
        p2=p2,
        difference=diff,
        difference_pct_points=diff * 100.0,
        relative_difference=rel_diff,
        z_statistic=z_stat,
        p_value=p_value,
        test_method=method,
        is_significant=stat_sig,
        is_statistically_significant=stat_sig,
        is_practically_significant=prac_sig,
        significance_summary=summary,
        ci_group1=ci1,
        ci_group2=ci2,
    )


def assess_sample_adequacy(
    sample_size: Optional[int],
    is_confirmed: bool,
    is_partial_window: bool = False,
    min_adequate_n: int = 30,
) -> SampleAdequacyResult:
    """Assess whether a sample is adequate for statistical inference.

    Returns one of ``'adequate'``, ``'small_sample'``, ``'incomplete'``, or
    ``'unavailable'`` along with an actionable warning note when not adequate.
    """
    if min_adequate_n <= 0:
        raise ValueError(f"min_adequate_n must be > 0, got {min_adequate_n!r}")

    if sample_size is None or sample_size <= 0:
        return SampleAdequacyResult(
            level="unavailable",
            sample_size=sample_size,
            is_confirmed=is_confirmed,
            is_partial_window=is_partial_window,
            is_adequate=False,
            warning="Sample is unavailable (sample_size is 0 or missing).",
        )

    if is_partial_window:
        return SampleAdequacyResult(
            level="incomplete",
            sample_size=sample_size,
            is_confirmed=is_confirmed,
            is_partial_window=True,
            is_adequate=False,
            warning=(
                "Measurement window is partial; interim counts may shift once "
                "all deliveries settle."
            ),
        )

    if not is_confirmed:
        return SampleAdequacyResult(
            level="incomplete",
            sample_size=sample_size,
            is_confirmed=False,
            is_partial_window=False,
            is_adequate=False,
            warning=(
                "Metric status is not confirmed (pending or unsettled); do not "
                "treat as final."
            ),
        )

    if sample_size < min_adequate_n:
        return SampleAdequacyResult(
            level="small_sample",
            sample_size=sample_size,
            is_confirmed=True,
            is_partial_window=False,
            is_adequate=False,
            warning=(
                f"Small sample size (n={sample_size} < {min_adequate_n}); "
                "confidence intervals are wide and statistical power is limited."
            ),
        )

    return SampleAdequacyResult(
        level="adequate",
        sample_size=sample_size,
        is_confirmed=True,
        is_partial_window=False,
        is_adequate=True,
        warning=None,
    )
