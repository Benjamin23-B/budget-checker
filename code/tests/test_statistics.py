"""Unit tests for code/analytics/statistics.py."""

import pytest

from code.analytics.statistics import (
    assess_practical_significance,
    assess_sample_adequacy,
    two_proportion_comparison,
    validate_proportion_metric,
    wilson_confidence_interval,
)


def test_wilson_ci_zero_total_returns_none_bounds():
    res = wilson_confidence_interval(0, 0)
    assert res.sample_size == 0
    assert res.point_estimate is None
    assert res.lower is None
    assert res.upper is None
    assert res.point_estimate_pct is None
    assert res.lower_pct is None
    assert res.upper_pct is None


def test_wilson_ci_boundaries_and_standard_case():
    zero_succ = wilson_confidence_interval(0, 50)
    assert zero_succ.point_estimate == 0.0
    assert zero_succ.lower == 0.0
    assert 0.0 < zero_succ.upper < 0.1

    all_succ = wilson_confidence_interval(50, 50)
    assert all_succ.point_estimate == 1.0
    assert 0.9 < all_succ.lower < 1.0
    assert all_succ.upper == 1.0

    mid = wilson_confidence_interval(50, 100, confidence=0.95)
    assert mid.sample_size == 100
    assert mid.point_estimate == pytest.approx(0.5)
    assert mid.point_estimate_pct == pytest.approx(50.0)
    assert mid.lower == pytest.approx(0.4038315, abs=1e-5)
    assert mid.upper == pytest.approx(0.5961685, abs=1e-5)
    assert mid.lower_pct == pytest.approx(mid.lower * 100.0)
    assert mid.upper_pct == pytest.approx(mid.upper * 100.0)


def test_wilson_ci_invalid_inputs():
    with pytest.raises(ValueError):
        wilson_confidence_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(5, 10, confidence=1.0)


def test_two_proportion_large_sample_z_test():
    res = two_proportion_comparison(120, 1000, 80, 1000, alpha=0.05)
    assert res.test_method == "two_proportion_z"
    assert res.p1 == pytest.approx(0.12)
    assert res.p2 == pytest.approx(0.08)
    assert res.difference == pytest.approx(0.04)
    assert res.difference_pct_points == pytest.approx(4.0)
    assert res.relative_difference == pytest.approx(0.5)
    assert res.z_statistic == pytest.approx(2.981424, abs=1e-5)
    assert res.p_value == pytest.approx(0.002869, abs=1e-5)
    assert res.is_significant is True
    assert res.is_statistically_significant is True


def test_two_proportion_small_sample_uses_fisher_exact():
    res = two_proportion_comparison(8, 10, 2, 10, alpha=0.05)
    assert res.test_method == "fisher_exact"
    assert res.p_value is not None
    assert res.p_value == pytest.approx(0.023014, abs=1e-4)
    assert res.is_significant is True


def test_two_proportion_zero_sample_and_equal_extremes():
    unavail = two_proportion_comparison(0, 0, 5, 20)
    assert unavail.test_method == "unavailable"
    assert unavail.p_value is None
    assert unavail.is_significant is False

    both_zero = two_proportion_comparison(0, 50, 0, 50)
    assert both_zero.z_statistic == 0.0
    assert both_zero.p_value == 1.0
    assert both_zero.is_significant is False


def test_statistical_vs_practical_significance():
    # Huge sample with tiny 0.2 pp difference -> statistically significant, not practically
    tiny_effect = two_proportion_comparison(
        5200, 100000, 5000, 100000, alpha=0.05, min_practical_diff=0.01
    )
    assert tiny_effect.is_statistically_significant is True
    assert tiny_effect.is_practically_significant is False

    # Small sample with 10 pp difference -> practically meaningful, not statistically significant
    small_n = two_proportion_comparison(
        6, 20, 4, 20, alpha=0.05, min_practical_diff=0.05
    )
    assert small_n.is_statistically_significant is False
    assert small_n.is_practically_significant is True

    prac = assess_practical_significance(0.004, min_practical_diff=0.01)
    assert prac.is_practically_significant is False


def test_assess_sample_adequacy():
    assert assess_sample_adequacy(0, is_confirmed=True).level == "unavailable"
    assert assess_sample_adequacy(None, is_confirmed=True).level == "unavailable"

    partial = assess_sample_adequacy(100, is_confirmed=True, is_partial_window=True)
    assert partial.level == "incomplete"
    assert partial.is_adequate is False
    assert partial.warning is not None

    unconfirmed = assess_sample_adequacy(100, is_confirmed=False)
    assert unconfirmed.level == "incomplete"
    assert unconfirmed.is_adequate is False

    small = assess_sample_adequacy(15, is_confirmed=True)
    assert small.level == "small_sample"
    assert small.is_adequate is False
    assert small.warning is not None

    adequate = assess_sample_adequacy(50, is_confirmed=True)
    assert adequate.level == "adequate"
    assert adequate.is_adequate is True
    assert adequate.warning is None


def test_validate_proportion_metric_blocks_cost_metrics():
    validate_proportion_metric("ctr", unit="%")
    validate_proportion_metric("conversion_rate", unit="proportion")

    with pytest.raises(ValueError):
        validate_proportion_metric("cost_per_outcome", unit="USD")
    with pytest.raises(ValueError):
        validate_proportion_metric("cpc_usd", unit="")
    with pytest.raises(ValueError):
        validate_proportion_metric("net_value", unit="USD")
