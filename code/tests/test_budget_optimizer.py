"""Tests for deterministic Phase 7 budget_optimizer and 37-case integration."""

from __future__ import annotations

from datetime import date

import pytest

from code.analytics.budget_optimizer import (
    BudgetOptimizationResult,
    optimize_budget,
)
from code.ingestion import load_sample_marketing_requests, load_sample_outputs
from code.schemas import (
    AdLimit,
    AllocationItem,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)


def _make_request(
    case_id: str = "case_syn",
    budget_usd: float = 200.0,
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_metric: str = "complaint_rate",
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 5.0,
    as_of: date = date(2026, 6, 15),
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id="camp_syn",
        question="Synthetic optimizer test",
        as_of=as_of,
        decision_deadline=date(2026, 6, 20),
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event="purchase",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_scope(
    scope_id: str = "scope_1",
    eligible: int | None = 1,
    max_spend_usd: float | None = None,
) -> CaseScope:
    return CaseScope(
        scope_id=scope_id,
        case_id="case_syn",
        country="US",
        region="NA",
        audience="broad",
        platform="Meta",
        channel="social",
        device="mobile",
        os="iOS",
        language="en",
        age_band="25-34",
        eligible=eligible,
        max_spend_usd=max_spend_usd,
    )


def _make_delivery(
    delivery_id: str,
    ad_id: str,
    scope_id: str = "scope_1",
    spend_usd: float = 50.0,
    delivery_date: date = date(2026, 6, 10),
) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=delivery_id,
        scope_id=scope_id,
        delivery_date=delivery_date,
        impressions=1000,
        clicks=100,
        interactions=120,
        spend_usd=spend_usd,
        ad_id=ad_id,
    )


def _make_outcome(
    report_id: str,
    delivery_id: str,
    count: int | None = 10,
    reported_on: date = date(2026, 6, 12),
    settles_on: date | None = None,
) -> OutcomeReport:
    return OutcomeReport(
        report_id=report_id,
        delivery_id=delivery_id,
        event="purchase",
        stage="outcome",
        count=count,
        reported_on=reported_on,
        settles_on=settles_on,
    )


def _make_secondary(
    report_id: str,
    delivery_id: str,
    numerator: int | None = 1,
    denominator: int = 100,
    reported_on: date = date(2026, 6, 12),
    settles_on: date | None = None,
) -> SecondaryReport:
    return SecondaryReport(
        report_id=report_id,
        delivery_id=delivery_id,
        metric="complaint_rate",
        numerator=numerator,
        denominator=denominator,
        window_days=7,
        reported_on=reported_on,
        settles_on=settles_on,
    )


def _make_limit(
    limit_id: str,
    ad_id: str,
    scope_id: str = "scope_1",
    max_spend_usd: float = 100.0,
    remaining_capacity: int | None = 10,
    effective_on: date = date(2026, 6, 10),
    reported_on: date = date(2026, 6, 10),
) -> AdLimit:
    return AdLimit(
        limit_id=limit_id,
        scope_id=scope_id,
        ad_id=ad_id,
        max_spend_usd=max_spend_usd,
        remaining_capacity=remaining_capacity,
        effective_on=effective_on,
        reported_on=reported_on,
        reason="signed limit",
    )


# ---------------------------------------------------------------------------
# 1. Caps: shared scope cap, ad_limits cap, and remaining_capacity=0
# ---------------------------------------------------------------------------


def test_shared_scope_cap_across_multiple_ads() -> None:
    req = _make_request(budget_usd=200.0, objective="cost_per_outcome")
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=100.0)
    deliveries = [
        _make_delivery("d1", "ad_1", "scope_1", spend_usd=50.0),  # CPO = 5.0
        _make_delivery("d2", "ad_2", "scope_1", spend_usd=50.0),  # CPO = 10.0
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=10),
        _make_outcome("o2", "d2", count=5),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=1, denominator=100),
        _make_secondary("s2", "d2", numerator=1, denominator=100),
    ]
    limits = [
        _make_limit("l1", "ad_1", "scope_1", max_spend_usd=70.0),
        _make_limit("l2", "ad_2", "scope_1", max_spend_usd=80.0),
    ]

    res = optimize_budget(
        req,
        scopes=[scope],
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=limits,
    )

    assert isinstance(res, BudgetOptimizationResult)
    assert all(isinstance(a, AllocationItem) for a in res.allocations)
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in res.allocations}
    # ad_1 ranked first gets its ad_limit 70; ad_2 gets remaining scope cap 100 - 70 = 30
    assert alloc_map == {("ad_1", "scope_1"): 70.0, ("ad_2", "scope_1"): 30.0}
    assert sum(a.allocation_usd for a in res.allocations) <= 100.0
    assert res.allocated_budget_usd == 100.0
    assert res.unallocated_budget_usd == 100.0
    assert res.allocated_budget_usd + res.unallocated_budget_usd == req.budget_usd
    assert res.unallocated_reasons[0].code == "cap_constrained"


def test_ad_limit_cap_and_zero_remaining_capacity_rejection() -> None:
    req = _make_request(budget_usd=150.0, objective="cost_per_outcome")
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=200.0)
    deliveries = [
        _make_delivery("d1", "ad_1", "scope_1", spend_usd=50.0),
        _make_delivery("d2", "ad_2", "scope_1", spend_usd=50.0),
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=20),  # better CPO, but remaining_capacity=0
        _make_outcome("o2", "d2", count=10),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=1, denominator=100),
        _make_secondary("s2", "d2", numerator=1, denominator=100),
    ]
    limits = [
        _make_limit("l1", "ad_1", "scope_1", max_spend_usd=100.0, remaining_capacity=0),
        _make_limit("l2", "ad_2", "scope_1", max_spend_usd=60.0, remaining_capacity=5),
    ]

    res = optimize_budget(
        req,
        scopes=[scope],
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=limits,
    )

    assert len(res.allocations) == 1
    assert res.allocations[0].ad_variant_id == "ad_2"
    assert res.allocations[0].allocation_usd == 60.0
    assert res.unallocated_budget_usd == 90.0

    rejected_ad1 = next(c for c in res.rejected_candidates if c.ad_id == "ad_1")
    assert not rejected_ad1.eligible
    assert rejected_ad1.rejection_reason is not None
    assert "zero_remaining_capacity" in rejected_ad1.rejection_reason


# ---------------------------------------------------------------------------
# 2. Strict filtering: unknown/failing secondary, zero outcomes, negative net value
# ---------------------------------------------------------------------------


def test_unknown_and_failing_secondary_constraints_rejected() -> None:
    req = _make_request(budget_usd=100.0, secondary_operator="<=", secondary_limit_pct=5.0)
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=200.0)
    deliveries = [
        _make_delivery("d1", "ad_fail", "scope_1", spend_usd=50.0),
        _make_delivery("d2", "ad_pending", "scope_1", spend_usd=50.0),
        _make_delivery("d3", "ad_pass", "scope_1", spend_usd=50.0),
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=20),
        _make_outcome("o2", "d2", count=20),
        _make_outcome("o3", "d3", count=10),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=8, denominator=100),  # 8% > 5% FAIL
        _make_secondary(
            "s2", "d2", numerator=None, denominator=100, settles_on=date(2026, 6, 18)
        ),  # pending UNKNOWN
        _make_secondary("s3", "d3", numerator=2, denominator=100),  # 2% <= 5% PASS
    ]

    res = optimize_budget(
        req,
        scopes=[scope],
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=[],
    )

    assert [(a.ad_variant_id, a.allocation_usd) for a in res.allocations] == [
        ("ad_pass", 100.0)
    ]
    rej_map = {c.ad_id: c for c in res.rejected_candidates}
    assert "secondary_constraint_failed" in (rej_map["ad_fail"].rejection_reason or "")
    assert "secondary_constraint_unknown" in (rej_map["ad_pending"].rejection_reason or "")
    assert any(
        t.ad_id == "ad_pending" and t.blocker == "secondary_constraint_unknown"
        for t in res.what_would_change_decision
    )


def test_zero_qualifying_outcomes_and_ineligible_scope_rejected() -> None:
    req = _make_request(budget_usd=100.0)
    scopes = [
        _make_scope("scope_elig", eligible=1, max_spend_usd=100.0),
        _make_scope("scope_inelig", eligible=0, max_spend_usd=100.0),
    ]
    deliveries = [
        _make_delivery("d1", "ad_zero", "scope_elig", spend_usd=50.0),
        _make_delivery("d2", "ad_inelig", "scope_inelig", spend_usd=50.0),
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=0),
        _make_outcome("o2", "d2", count=10),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=1, denominator=100),
        _make_secondary("s2", "d2", numerator=1, denominator=100),
    ]

    res = optimize_budget(
        req,
        scopes=scopes,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=[],
    )

    assert res.allocations == []
    assert res.allocated_budget_usd == 0.0
    assert res.unallocated_budget_usd == 100.0
    assert res.unallocated_reasons[0].code == "no_eligible_candidates"
    rej_map = {c.ad_id: c for c in res.rejected_candidates}
    assert "zero_qualifying_outcomes" in (rej_map["ad_zero"].rejection_reason or "")
    assert "ineligible_scope" in (rej_map["ad_inelig"].rejection_reason or "")


def test_negative_net_value_rejected_and_positive_ranked_by_nv_per_usd() -> None:
    req = _make_request(
        budget_usd=120.0,
        objective="net_value",
        outcome_value_usd=10.0,
        incentive_cost_usd=0.0,
    )
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=200.0)
    deliveries = [
        _make_delivery("d1", "ad_neg", "scope_1", spend_usd=100.0),   # 5*10 - 100 = -50
        _make_delivery("d2", "ad_low", "scope_1", spend_usd=50.0),    # 10*10 - 50 = +50 (1.0/USD)
        _make_delivery("d3", "ad_high", "scope_1", spend_usd=50.0),   # 15*10 - 50 = +100 (2.0/USD)
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=5),
        _make_outcome("o2", "d2", count=10),
        _make_outcome("o3", "d3", count=15),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=1, denominator=100),
        _make_secondary("s2", "d2", numerator=1, denominator=100),
        _make_secondary("s3", "d3", numerator=1, denominator=100),
    ]
    limits = [
        _make_limit("l1", "ad_high", "scope_1", max_spend_usd=70.0),
        _make_limit("l2", "ad_low", "scope_1", max_spend_usd=70.0),
    ]

    res = optimize_budget(
        req,
        scopes=[scope],
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=limits,
    )

    assert [c.ad_id for c in res.ranked_candidates] == ["ad_high", "ad_low"]
    assert [(a.ad_variant_id, a.allocation_usd) for a in res.allocations] == [
        ("ad_high", 70.0),
        ("ad_low", 50.0),
    ]
    assert res.allocated_budget_usd == 120.0
    assert res.unallocated_budget_usd == 0.0
    rej_neg = next(c for c in res.rejected_candidates if c.ad_id == "ad_neg")
    assert "non_positive_net_value" in (rej_neg.rejection_reason or "")


def test_max_confirmed_outcomes_ranking() -> None:
    req = _make_request(budget_usd=80.0, objective="max_confirmed_outcomes")
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=200.0)
    deliveries = [
        _make_delivery("d1", "ad_a", "scope_1", spend_usd=40.0),  # 0.25 outcomes/USD
        _make_delivery("d2", "ad_b", "scope_1", spend_usd=40.0),  # 0.50 outcomes/USD
    ]
    outcomes = [
        _make_outcome("o1", "d1", count=10),
        _make_outcome("o2", "d2", count=20),
    ]
    secondaries = [
        _make_secondary("s1", "d1", numerator=1, denominator=100),
        _make_secondary("s2", "d2", numerator=1, denominator=100),
    ]
    limits = [
        _make_limit("l1", "ad_a", "scope_1", max_spend_usd=50.0),
        _make_limit("l2", "ad_b", "scope_1", max_spend_usd=50.0),
    ]

    res = optimize_budget(
        req,
        scopes=[scope],
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondaries,
        ad_limits=limits,
    )

    assert [c.ad_id for c in res.ranked_candidates] == ["ad_b", "ad_a"]
    assert [(a.ad_variant_id, a.allocation_usd) for a in res.allocations] == [
        ("ad_b", 50.0),
        ("ad_a", 30.0),
    ]
    assert res.allocated_budget_usd + res.unallocated_budget_usd == 80.0


# ---------------------------------------------------------------------------
# 3. Integration test across all 37 sample_marketing_requests.csv cases
# ---------------------------------------------------------------------------


def test_integration_all_37_sample_cases_match_sample_output() -> None:
    """Verify optimizer matches sample_output.csv allocations and unallocated budget.

    Nuance:
    - In case_01, ad_13 (scope_29, CPO=$6.00) ranks ahead of ad_12 (scope_110,
      CPO=$9.00), whereas sample_output.csv serializes allocations_json sorted by
      ad_variant_id. Both represent the exact same (ad_variant_id, scope_id) ->
      allocation_usd mapping and exact same unallocated_budget_usd.
    """
    requests = load_sample_marketing_requests()
    expected_outputs = {out.case_id: out for out in load_sample_outputs()}
    assert len(requests) == 37

    for req in requests:
        res = optimize_budget(req)
        exp = expected_outputs[req.case_id]

        got_map = {
            (a.ad_variant_id, a.scope.scope_id): a.allocation_usd
            for a in res.allocations
        }
        exp_map = {
            (a.ad_variant_id, a.scope.scope_id): a.allocation_usd
            for a in exp.allocations_json
        }
        assert got_map == exp_map, f"Allocation mismatch on {req.case_id}"
        assert res.unallocated_budget_usd == pytest.approx(
            exp.unallocated_budget_usd, abs=1e-6
        ), f"Unallocated budget mismatch on {req.case_id}"
        assert res.allocated_budget_usd + res.unallocated_budget_usd == pytest.approx(
            req.budget_usd, abs=1e-6
        ), f"Budget reconciliation failed on {req.case_id}"
        assert all(a.allocation_usd >= 0.0 for a in res.allocations)
