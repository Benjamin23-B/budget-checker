"""Tests for deterministic constraint_engine and Phase 3 integration."""

from __future__ import annotations

from datetime import date

import pytest

from code.analytics import (
    aggregate_placement_metrics,
    compute_primary_metric,
)
from code.analytics.constraint_engine import (
    evaluate_candidate_constraints,
    evaluate_case_constraints,
    evaluate_scope_eligibility,
    evaluate_secondary_constraint,
    evaluate_spend_cap,
)
from code.ingestion import load_sample_marketing_requests, load_sample_outputs
from code.repositories import (
    get_ad_limits,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import AdLimit, CaseScope, MarketingRequest, SecondaryReport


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


def _make_request(
    as_of: date = date(2026, 6, 15),
    budget_usd: float = 5000.0,
    secondary_metric: str = "complaint_rate",
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 2.0,
) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_syn",
        campaign_id="camp_syn",
        question="Synthetic test",
        as_of=as_of,
        decision_deadline=date(2026, 6, 20),
        budget_usd=budget_usd,
        objective="cost_per_outcome",
        success_event="purchase",
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_secondary_report(
    report_id: str,
    delivery_id: str = "del_1",
    metric: str = "complaint_rate",
    numerator: int | None = 1,
    denominator: int = 100,
    window_days: int = 7,
    reported_on: date = date(2026, 6, 10),
    settles_on: date | None = None,
) -> SecondaryReport:
    return SecondaryReport(
        report_id=report_id,
        delivery_id=delivery_id,
        metric=metric,
        numerator=numerator,
        denominator=denominator,
        window_days=window_days,
        reported_on=reported_on,
        settles_on=settles_on,
    )


def _make_ad_limit(
    limit_id: str,
    scope_id: str = "scope_1",
    ad_id: str = "ad_1",
    max_spend_usd: float = 1000.0,
    remaining_capacity: int | None = 50,
    effective_on: date = date(2026, 6, 10),
    reported_on: date = date(2026, 6, 10),
    reason: str = "policy",
) -> AdLimit:
    return AdLimit(
        limit_id=limit_id,
        scope_id=scope_id,
        ad_id=ad_id,
        max_spend_usd=max_spend_usd,
        remaining_capacity=remaining_capacity,
        effective_on=effective_on,
        reported_on=reported_on,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 1. Scope eligibility (eligible == 1 vs 0 vs None)
# ---------------------------------------------------------------------------


def test_scope_eligibility_pass_fail_unknown() -> None:
    res_pass = evaluate_scope_eligibility(_make_scope("s_1", eligible=1))
    assert res_pass.status == "PASS"
    assert res_pass.eligible == 1
    assert res_pass.source_ids == ["s_1"]

    res_fail = evaluate_scope_eligibility(_make_scope("s_0", eligible=0))
    assert res_fail.status == "FAIL"
    assert res_fail.eligible == 0
    assert res_fail.source_ids == ["s_0"]

    res_unknown = evaluate_scope_eligibility(_make_scope("s_none", eligible=None))
    assert res_unknown.status == "UNKNOWN"
    assert res_unknown.eligible is None
    assert res_unknown.source_ids == ["s_none"]


def test_candidate_constraints_respect_scope_eligibility() -> None:
    as_of = date(2026, 6, 15)
    req = _make_request(as_of=as_of)
    passing_sec = [_make_secondary_report("r1", numerator=1, denominator=100)]

    eval_ineligible = evaluate_candidate_constraints(
        ad_id="ad_1",
        scope=_make_scope("s_0", eligible=0, max_spend_usd=2000.0),
        request=req,
        secondary_reports=passing_sec,
        ad_limits=[],
    )
    assert eval_ineligible.overall_status == "FAIL"
    assert eval_ineligible.is_allocatable is False
    assert eval_ineligible.max_allocatable_usd == 0.0

    eval_unknown = evaluate_candidate_constraints(
        ad_id="ad_1",
        scope=_make_scope("s_none", eligible=None, max_spend_usd=2000.0),
        request=req,
        secondary_reports=passing_sec,
        ad_limits=[],
    )
    assert eval_unknown.overall_status == "UNKNOWN"
    assert eval_unknown.is_allocatable is False
    assert eval_unknown.max_allocatable_usd == 0.0


# ---------------------------------------------------------------------------
# 2. Secondary metric tri-state (PASS, FAIL, UNKNOWN; <= and >=)
# ---------------------------------------------------------------------------


def test_secondary_constraint_lte_pass_and_fail() -> None:
    as_of = date(2026, 6, 15)
    # 2 / 100 = 2.0% <= 2.0% -> PASS (boundary)
    res_boundary = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r1", numerator=2, denominator=100)],
        metric="complaint_rate",
        operator="<=",
        limit_pct=2.0,
        as_of=as_of,
    )
    assert res_boundary.status == "PASS"
    assert res_boundary.meets_limit is True
    assert res_boundary.metric_status == "confirmed"
    assert res_boundary.value == pytest.approx(2.0)
    assert res_boundary.source_ids == ["r1"]

    # 3 / 100 = 3.0% <= 2.0% -> FAIL
    res_fail = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r2", numerator=3, denominator=100)],
        metric="complaint_rate",
        operator="<=",
        limit_pct=2.0,
        as_of=as_of,
    )
    assert res_fail.status == "FAIL"
    assert res_fail.meets_limit is False
    assert res_fail.metric_status == "confirmed"
    assert res_fail.value == pytest.approx(3.0)


def test_secondary_constraint_gte_pass_and_fail() -> None:
    as_of = date(2026, 6, 15)
    # 80 / 100 = 80.0% >= 80.0% -> PASS (boundary)
    res_pass = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r1", metric="completion_rate", numerator=80, denominator=100)],
        metric="completion_rate",
        operator=">=",
        limit_pct=80.0,
        as_of=as_of,
    )
    assert res_pass.status == "PASS"
    assert res_pass.meets_limit is True
    assert res_pass.metric_status == "confirmed"
    assert res_pass.value == pytest.approx(80.0)

    # 79 / 100 = 79.0% >= 80.0% -> FAIL
    res_fail = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r2", metric="completion_rate", numerator=79, denominator=100)],
        metric="completion_rate",
        operator=">=",
        limit_pct=80.0,
        as_of=as_of,
    )
    assert res_fail.status == "FAIL"
    assert res_fail.meets_limit is False
    assert res_fail.metric_status == "confirmed"
    assert res_fail.value == pytest.approx(79.0)


def test_secondary_constraint_unknown_pending_and_unavailable() -> None:
    as_of = date(2026, 6, 15)

    # Pending: numerator is None with settles_on
    for op in ("<=", ">="):
        res_pending = evaluate_secondary_constraint(
            reports=[
                _make_secondary_report(
                    "r_pend",
                    numerator=None,
                    denominator=250,
                    window_days=14,
                    settles_on=date(2026, 6, 18),
                )
            ],
            metric="complaint_rate",
            operator=op,  # type: ignore[arg-type]
            limit_pct=2.0,
            as_of=as_of,
        )
        assert res_pending.status == "UNKNOWN"
        assert res_pending.meets_limit is None
        assert res_pending.metric_status == "pending"
        assert res_pending.value is None
        assert res_pending.denominator == 250
        assert res_pending.window_days == 14
        assert res_pending.settles_on == date(2026, 6, 18)
        assert res_pending.source_ids == ["r_pend"]

    # Unavailable: no reports <= as_of
    res_empty = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r_future", reported_on=date(2026, 6, 16))],
        metric="complaint_rate",
        operator="<=",
        limit_pct=2.0,
        as_of=as_of,
    )
    assert res_empty.status == "UNKNOWN"
    assert res_empty.meets_limit is None
    assert res_empty.metric_status == "unavailable"
    assert res_empty.value is None

    # Unavailable: zero denominator
    res_zero_denom = evaluate_secondary_constraint(
        reports=[_make_secondary_report("r_zero", numerator=0, denominator=0)],
        metric="complaint_rate",
        operator=">=",
        limit_pct=50.0,
        as_of=as_of,
    )
    assert res_zero_denom.status == "UNKNOWN"
    assert res_zero_denom.meets_limit is None
    assert res_zero_denom.metric_status == "unavailable"
    assert res_zero_denom.value is None


def test_secondary_constraint_deduplicates_by_delivery_and_ignores_future() -> None:
    as_of = date(2026, 6, 15)
    reports = [
        # Older report for del_1 (would fail if used)
        _make_secondary_report("r_old", delivery_id="del_1", numerator=10, denominator=100, reported_on=date(2026, 6, 8)),
        # Newer report for del_1 <= as_of (1 / 100 = 1% -> PASS)
        _make_secondary_report("r_new", delivery_id="del_1", numerator=1, denominator=100, reported_on=date(2026, 6, 12)),
        # Future report > as_of (must be ignored)
        _make_secondary_report("r_fut", delivery_id="del_1", numerator=50, denominator=100, reported_on=date(2026, 6, 16)),
    ]
    res = evaluate_secondary_constraint(
        reports=reports,
        metric="complaint_rate",
        operator="<=",
        limit_pct=2.0,
        as_of=as_of,
    )
    assert res.status == "PASS"
    assert res.meets_limit is True
    assert res.value == pytest.approx(1.0)
    assert res.source_ids == ["r_new"]


# ---------------------------------------------------------------------------
# 3. Spend caps & remaining_capacity
# ---------------------------------------------------------------------------


def test_spend_cap_scope_and_ad_limit_as_of_filtering() -> None:
    as_of = date(2026, 6, 15)
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=3000.0)
    limits = [
        # Earlier active limit
        _make_ad_limit("lim_1", max_spend_usd=2500.0, remaining_capacity=20, effective_on=date(2026, 6, 5), reported_on=date(2026, 6, 5)),
        # Latest active limit <= as_of
        _make_ad_limit("lim_2", max_spend_usd=1500.0, remaining_capacity=10, effective_on=date(2026, 6, 12), reported_on=date(2026, 6, 12)),
        # Future reported_on > as_of (must be excluded)
        _make_ad_limit("lim_fut_rep", max_spend_usd=100.0, remaining_capacity=0, effective_on=date(2026, 6, 10), reported_on=date(2026, 6, 16)),
        # Future effective_on > as_of (must be excluded)
        _make_ad_limit("lim_fut_eff", max_spend_usd=100.0, remaining_capacity=0, effective_on=date(2026, 6, 16), reported_on=date(2026, 6, 12)),
    ]

    cap = evaluate_spend_cap(scope=scope, ad_id="ad_1", ad_limits=limits, as_of=as_of)
    assert cap.status == "PASS"
    assert cap.scope_max_spend_usd == 3000.0
    assert cap.ad_max_spend_usd == 1500.0
    assert cap.effective_max_spend_usd == 1500.0
    assert cap.remaining_capacity == 10
    assert cap.active_limit_id == "lim_2"
    assert cap.source_ids == ["scope_1", "lim_2"]


def test_spend_cap_zero_remaining_capacity_and_zero_max_spend_fail() -> None:
    as_of = date(2026, 6, 15)
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=3000.0)

    # remaining_capacity == 0 must FAIL even if max_spend_usd > 0
    cap_zero_rem = evaluate_spend_cap(
        scope=scope,
        ad_id="ad_1",
        ad_limits=[_make_ad_limit("lim_zero_rem", max_spend_usd=2000.0, remaining_capacity=0)],
        as_of=as_of,
    )
    assert cap_zero_rem.status == "FAIL"
    assert cap_zero_rem.remaining_capacity == 0
    assert cap_zero_rem.active_limit_id == "lim_zero_rem"

    # scope.max_spend_usd == 0 must FAIL
    cap_zero_scope = evaluate_spend_cap(
        scope=_make_scope("scope_zero", eligible=1, max_spend_usd=0.0),
        ad_id="ad_1",
        ad_limits=[],
        as_of=as_of,
    )
    assert cap_zero_scope.status == "FAIL"
    assert cap_zero_scope.effective_max_spend_usd == 0.0

    # ad_limit.max_spend_usd == 0 must FAIL
    cap_zero_ad = evaluate_spend_cap(
        scope=scope,
        ad_id="ad_1",
        ad_limits=[_make_ad_limit("lim_zero_usd", max_spend_usd=0.0, remaining_capacity=5)],
        as_of=as_of,
    )
    assert cap_zero_ad.status == "FAIL"
    assert cap_zero_ad.effective_max_spend_usd == 0.0


def test_candidate_max_allocatable_usd_clamped_by_budget_and_caps() -> None:
    as_of = date(2026, 6, 15)
    req = _make_request(as_of=as_of, budget_usd=1200.0)
    scope = _make_scope("scope_1", eligible=1, max_spend_usd=3000.0)
    sec = [_make_secondary_report("r1", numerator=1, denominator=100)]

    # Capped by request.budget_usd (1200 < 2000)
    eval_budget = evaluate_candidate_constraints(
        ad_id="ad_1",
        scope=scope,
        request=req,
        secondary_reports=sec,
        ad_limits=[_make_ad_limit("lim_1", max_spend_usd=2000.0, remaining_capacity=10)],
    )
    assert eval_budget.overall_status == "PASS"
    assert eval_budget.is_allocatable is True
    assert eval_budget.max_allocatable_usd == pytest.approx(1200.0)

    # Capped by ad_limit (800 < 1200)
    eval_ad = evaluate_candidate_constraints(
        ad_id="ad_1",
        scope=scope,
        request=req,
        secondary_reports=sec,
        ad_limits=[_make_ad_limit("lim_2", max_spend_usd=800.0, remaining_capacity=10)],
    )
    assert eval_ad.overall_status == "PASS"
    assert eval_ad.is_allocatable is True
    assert eval_ad.max_allocatable_usd == pytest.approx(800.0)


# ---------------------------------------------------------------------------
# 4. Integration check across all 37 sample_output.csv cases
# ---------------------------------------------------------------------------


def test_integration_all_37_sample_outputs() -> None:
    requests = {r.case_id: r for r in load_sample_marketing_requests()}
    outputs = {o.case_id: o for o in load_sample_outputs()}
    assert len(requests) == 37
    assert len(outputs) == 37

    checked_metrics = 0
    checked_allocations = 0

    for case_id, req in requests.items():
        expected = outputs[case_id]
        scopes = get_case_scopes(case_id)
        scope_ids = [s.scope_id for s in scopes]
        deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
        delivery_ids = [d.delivery_id for d in deliveries]
        outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
        secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)
        limits = get_ad_limits(scope_ids, req.as_of)

        # Metrics + Objective Engine
        placements = aggregate_placement_metrics(
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondary,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            as_of=req.as_of,
        )
        placement_by_key = {(p.ad_id, p.scope_id): p for p in placements}

        # Constraint Engine
        constraint_evals = evaluate_case_constraints(
            request=req,
            scopes=scopes,
            deliveries=deliveries,
            secondary_reports=secondary,
            ad_limits=limits,
        )
        eval_by_key = {(e.ad_id, e.scope_id): e for e in constraint_evals}

        # Check all decision_metrics_json entries against metrics + objective + constraint_engine
        for exp_metric in expected.decision_metrics_json:
            key = (exp_metric.ad_variant_id, exp_metric.scope.scope_id)
            assert key in placement_by_key
            assert key in eval_by_key

            primary = compute_primary_metric(placement_by_key[key], req, limits)
            assert primary.name == exp_metric.primary.name
            assert primary.unit == exp_metric.primary.unit
            assert primary.status == exp_metric.primary.status
            if exp_metric.primary.value is None:
                assert primary.value is None
            else:
                assert primary.value == pytest.approx(exp_metric.primary.value, abs=0.011)

            sec_report = eval_by_key[key].secondary.to_secondary_metric_report()
            assert sec_report.name == exp_metric.secondary.name
            assert sec_report.status == exp_metric.secondary.status
            assert sec_report.operator == exp_metric.secondary.operator
            assert sec_report.limit == exp_metric.secondary.limit
            assert sec_report.meets_limit == exp_metric.secondary.meets_limit
            if exp_metric.secondary.value is None:
                assert sec_report.value is None
            else:
                assert sec_report.value == pytest.approx(exp_metric.secondary.value, abs=0.011)

            checked_metrics += 1

        # Check all allocations_json entries are PASS, allocatable, and within caps
        total_allocated = 0.0
        for alloc in expected.allocations_json:
            key = (alloc.ad_variant_id, alloc.scope.scope_id)
            assert key in eval_by_key
            ev = eval_by_key[key]
            assert ev.overall_status == "PASS"
            assert ev.is_allocatable is True
            assert ev.max_allocatable_usd is not None
            assert alloc.allocation_usd <= ev.max_allocatable_usd + 1e-6
            total_allocated += alloc.allocation_usd
            checked_allocations += 1

        assert total_allocated <= req.budget_usd + 1e-6

    assert checked_metrics == 270
    assert checked_allocations == 59
