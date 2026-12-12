"""Tests for Phase 6 Experiment Intelligence (code/analytics/experiment_analyzer.py)."""

from __future__ import annotations

import json
from datetime import date

import pytest
from pydantic import ValidationError

from code.analytics.experiment_analyzer import (
    CompletedExperimentAnalysis,
    ExperimentDeadlineSpec,
    ExperimentPricingSpec,
    ProposedTestDesign,
    analyze_completed_experiments,
    assert_not_proposed_evidence,
    build_proposed_test_design,
    evaluate_cost_feasibility,
    evaluate_deadline_feasibility,
    filter_completed_evidence_for_rollout,
    parse_test_deadline_from_question,
    parse_test_pricing_from_question,
)
from code.ingestion import (
    load_marketing_requests,
    load_sample_marketing_requests,
    load_sample_outputs,
)
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_limits,
    get_ads_for_campaign,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import ComparisonItem, MarketingRequest


def _make_request(
    case_id: str = "case_syn",
    campaign_id: str = "camp_syn",
    question: str = "Propose a test.",
    as_of: date = date(2026, 6, 1),
    decision_deadline: date = date(2026, 6, 5),
    budget_usd: float = 100.0,
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question=question,
        as_of=as_of,
        decision_deadline=decision_deadline,
        budget_usd=budget_usd,
        objective="cost_per_outcome",
        success_event="first_fulfilled_order",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _load_real_case_completed_experiments(request: MarketingRequest) -> list[CompletedExperimentAnalysis]:
    scopes = get_case_scopes(request.case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_by_scopes(scope_ids, as_of=request.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    ab_records = get_ab_tests_by_deliveries(delivery_ids, as_of=request.as_of)
    outcomes = get_outcomes_by_deliveries(delivery_ids, as_of=request.as_of)
    secondary = get_secondary_by_deliveries(delivery_ids, as_of=request.as_of)
    ads = {a.ad_id: a for a in get_ads_for_campaign(request.campaign_id)}
    ad_limits = get_ad_limits(scope_ids, as_of=request.as_of)

    return analyze_completed_experiments(
        ab_records=ab_records,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondary,
        request=request,
        scopes_by_id={s.scope_id: s for s in scopes},
        ads_by_id=ads,
        ad_limits=ad_limits,
    )


# ---------------------------------------------------------------------------
# 1. Completed A/B analysis vs Proposed test separation
# ---------------------------------------------------------------------------


def test_completed_vs_proposed_separation_real_case_01() -> None:
    reqs = {r.case_id: r for r in load_sample_marketing_requests()}
    req = reqs["case_01"]

    completed = _load_real_case_completed_experiments(req)
    assert len(completed) == 1
    comp = completed[0]
    assert isinstance(comp, CompletedExperimentAnalysis)
    assert comp.status == "analyzed"
    assert comp.comparison_id == "ab-test_01"
    assert comp.is_completed is True
    assert comp.usable_for_rollout_funding is True

    comp_dict = comp.to_output_dict()
    assert comp_dict["status"] == "analyzed"
    assert comp_dict["comparison_id"] == "ab-test_01"
    assert comp_dict["arms"] == ["arm_01", "arm_02"]
    assert "decision_rule" not in comp_dict
    assert "estimated_cost_usd" not in comp_dict

    proposed = build_proposed_test_design(
        request=req,
        hypothesis="Showing order ahead first reduces cost per fulfilled first order.",
        control_arm="current opening",
        treatment_arm="order ahead shown first",
        varied=["opening scene"],
        held_fixed=["Seattle audience", "copy", "CTA", "offer", "placement"],
        decision_rule="Switch if the edit lowers cost per fulfilled first order and seven-day uninstalls stay at or below 10% after both arms settle.",
        evidence_gap="Seattle has no randomized opening-shot A/B test yet.",
    )
    assert proposed.status == "proposed"
    assert proposed.comparison_id is None
    assert proposed.is_completed is False
    assert proposed.usable_for_rollout_funding is False

    prop_dict = proposed.to_output_dict()
    assert prop_dict["status"] == "proposed"
    assert prop_dict["comparison_id"] is None
    assert prop_dict["arms"] == ["current opening", "order ahead shown first"]
    assert "estimated_cost_usd" not in prop_dict
    assert "available_for_test_usd" not in prop_dict
    assert "fits_budget" not in prop_dict
    assert "fits_deadline" not in prop_dict

    # Rollout funding filter excludes proposed tests and keeps only completed ones
    rollout_evidence = filter_completed_evidence_for_rollout([comp, proposed])
    assert rollout_evidence == [comp]

    with pytest.raises(ValueError, match="never completed evidence"):
        assert_not_proposed_evidence(proposed)


def test_proposed_test_cannot_be_marked_analyzed_or_have_comparison_id() -> None:
    with pytest.raises(ValidationError):
        ProposedTestDesign(
            status="analyzed",  # type: ignore[arg-type]
            hypothesis="Test",
            control_arm="A",
            treatment_arm="B",
            varied=["copy"],
            held_fixed=["audience"],
            primary_metric="cost_per_outcome",
            protected_secondary_metric="uninstall <= 10%",
            decision_rule="Switch if better",
            evidence_gap="No test yet",
        )

    with pytest.raises(ValidationError):
        ProposedTestDesign(
            comparison_id="ab-test_99",  # type: ignore[arg-type]
            hypothesis="Test",
            control_arm="A",
            treatment_arm="B",
            varied=["copy"],
            held_fixed=["audience"],
            primary_metric="cost_per_outcome",
            protected_secondary_metric="uninstall <= 10%",
            decision_rule="Switch if better",
            evidence_gap="No test yet",
        )


# ---------------------------------------------------------------------------
# 2. Cost feasibility (including one-time fees)
# ---------------------------------------------------------------------------


def test_cost_feasibility_with_and_without_one_time_fees() -> None:
    # Arm cost only
    req_simple = _make_request(
        question="A useful comparison requires at least $25 of media per arm."
    )
    pricing_simple = parse_test_pricing_from_question(req_simple.question)
    assert pricing_simple is not None
    assert pricing_simple.arm_cost_usd == 25.0
    assert pricing_simple.one_time_fee_usd == 0.0
    assert pricing_simple.total_estimated_cost_usd == 50.0

    est, avail, fits = evaluate_cost_feasibility(pricing_simple, unallocated_budget_usd=50.0)
    assert (est, avail, fits) == (50.0, 50.0, True)

    est, avail, fits = evaluate_cost_feasibility(pricing_simple, unallocated_budget_usd=49.0)
    assert (est, avail, fits) == (50.0, 49.0, False)

    # Arm cost + one-time setup fee
    req_fee = _make_request(
        question="A useful comparison requires at least $27 of media per arm plus a one-time $6 setup fee."
    )
    pricing_fee = parse_test_pricing_from_question(req_fee.question)
    assert pricing_fee is not None
    assert pricing_fee.arm_cost_usd == 27.0
    assert pricing_fee.one_time_fee_usd == 6.0
    assert pricing_fee.total_estimated_cost_usd == 60.0

    proposed_ok = build_proposed_test_design(
        request=req_fee,
        hypothesis="Earlier size cue reduces returns.",
        control_arm="Current ad",
        treatment_arm="Size cue first",
        varied=["size cue timing"],
        held_fixed=["audience", "placement"],
        decision_rule="Switch if cost per retained order drops and returns <= 10%.",
        evidence_gap="No size-cue test yet.",
        unallocated_budget_usd=65.0,
    )
    assert proposed_ok.estimated_cost_usd == 60.0
    assert proposed_ok.available_for_test_usd == 65.0
    assert proposed_ok.fits_budget is True

    proposed_short = build_proposed_test_design(
        request=req_fee,
        hypothesis="Earlier size cue reduces returns.",
        control_arm="Current ad",
        treatment_arm="Size cue first",
        varied=["size cue timing"],
        held_fixed=["audience", "placement"],
        decision_rule="Switch if cost per retained order drops and returns <= 10%.",
        evidence_gap="No size-cue test yet.",
        unallocated_budget_usd=58.0,
    )
    assert proposed_short.estimated_cost_usd == 60.0
    assert proposed_short.available_for_test_usd == 58.0
    assert proposed_short.fits_budget is False


def test_real_marketing_requests_one_time_fee_parsing() -> None:
    reqs = {r.case_id: r for r in load_marketing_requests()}

    # case_121: $27 per arm + $6 setup fee = $60
    p121 = parse_test_pricing_from_question(reqs["case_121"].question)
    assert p121 is not None
    assert p121.total_estimated_cost_usd == 60.0

    # case_153: $24 per arm + $12 setup fee = $60
    p153 = parse_test_pricing_from_question(reqs["case_153"].question)
    assert p153 is not None
    assert p153.total_estimated_cost_usd == 60.0

    # case_374: $20 per arm + $16 setup fee = $56
    p374 = parse_test_pricing_from_question(reqs["case_374"].question)
    assert p374 is not None
    assert p374.total_estimated_cost_usd == 56.0


# ---------------------------------------------------------------------------
# 3. Deadline feasibility
# ---------------------------------------------------------------------------


def test_deadline_feasibility_true_and_false() -> None:
    req = _make_request(
        question="Run a 2-arm test and say whether both arms can settle by December 13.",
        as_of=date(2026, 12, 9),
        decision_deadline=date(2026, 12, 11),
    )

    # 1 day delivery + 3 day reporting window -> settles 2026-12-13 <= 2026-12-13 (True)
    spec_ok = parse_test_deadline_from_question(
        req.question, as_of=req.as_of, delivery_days=1, reporting_window_days=3
    )
    assert spec_ok is not None
    assert spec_ok.deadline_date == date(2026, 12, 13)
    earliest, fits = evaluate_deadline_feasibility(spec_ok, as_of=req.as_of)
    assert earliest == date(2026, 12, 13)
    assert fits is True

    # 1 day delivery + 7 day reporting window -> settles 2026-12-17 > 2026-12-13 (False)
    proposed_late = build_proposed_test_design(
        request=req,
        hypothesis="Earlier prompt improves claims.",
        control_arm="Current video",
        treatment_arm="Earlier prompt",
        varied=["prompt timing"],
        held_fixed=["London audience", "placement"],
        decision_rule="Switch if cost per gift claim drops and rejections <= 11%.",
        evidence_gap="No prompt-timing test yet.",
        delivery_days=1,
        reporting_window_days=7,
    )
    assert proposed_late.fits_deadline is False
    out = proposed_late.to_output_dict()
    assert out["fits_deadline"] is False
    assert "fits_budget" not in out


def test_real_marketing_requests_deadline_parsing() -> None:
    reqs = {r.case_id: r for r in load_marketing_requests()}

    # case_138: "say whether both arms can settle by December 13"
    d138 = parse_test_deadline_from_question(
        reqs["case_138"].question, as_of=reqs["case_138"].as_of, delivery_days=1, reporting_window_days=7
    )
    assert d138 is not None
    assert d138.deadline_date == date(2026, 12, 13)
    assert evaluate_deadline_feasibility(d138, reqs["case_138"].as_of)[1] is False

    # case_433: "settled result by February 25"
    d433 = parse_test_deadline_from_question(
        reqs["case_433"].question, as_of=reqs["case_433"].as_of, delivery_days=1, reporting_window_days=1
    )
    assert d433 is not None
    assert d433.deadline_date == date(2026, 2, 25)
    assert evaluate_deadline_feasibility(d433, reqs["case_433"].as_of)[1] is True


# ---------------------------------------------------------------------------
# 4. Real sample_marketing_requests.csv + sample_output.csv alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_id,expected_fits_budget", [("case_636", True), ("case_637", False)])
def test_real_sample_cases_636_637_match_sample_output(
    case_id: str,
    expected_fits_budget: bool,
) -> None:
    reqs = {r.case_id: r for r in load_sample_marketing_requests()}
    outputs = {o.case_id: o for o in load_sample_outputs()}

    req = reqs[case_id]
    expected_out = outputs[case_id]
    expected_comp = expected_out.comparisons_json[0]

    proposed = build_proposed_test_design(
        request=req,
        hypothesis="Spelling out the expected-output check lowers cost per verified workflow.",
        control_arm=expected_comp.arms[0],
        treatment_arm=expected_comp.arms[1],
        varied=expected_comp.varied,
        held_fixed=expected_comp.held_fixed,
        decision_rule=expected_comp.decision_rule or "",
        evidence_gap="No controlled copy test for the second-sentence verification wording yet.",
        unallocated_budget_usd=expected_out.unallocated_budget_usd,
    )

    assert proposed.status == "proposed"
    assert proposed.comparison_id is None
    assert proposed.is_completed is False
    assert proposed.estimated_cost_usd == expected_comp.estimated_cost_usd
    assert proposed.available_for_test_usd == expected_comp.available_for_test_usd
    assert proposed.fits_budget is expected_fits_budget
    assert proposed.fits_budget == expected_comp.fits_budget
    assert proposed.fits_deadline is None

    item = proposed.to_comparison_item()
    assert isinstance(item, ComparisonItem)
    assert item.status == "proposed"
    assert item.comparison_id is None
    assert item.estimated_cost_usd == expected_comp.estimated_cost_usd
    assert item.available_for_test_usd == expected_comp.available_for_test_usd
    assert item.fits_budget is expected_fits_budget
    assert item.fits_deadline is None

    out_dict = proposed.to_output_dict()
    assert out_dict["estimated_cost_usd"] == 50
    assert out_dict["available_for_test_usd"] == int(expected_out.unallocated_budget_usd)
    assert out_dict["fits_budget"] is expected_fits_budget
    assert "fits_deadline" not in out_dict


def test_real_sample_case_32_completed_experiment() -> None:
    reqs = {r.case_id: r for r in load_sample_marketing_requests()}
    completed = _load_real_case_completed_experiments(reqs["case_32"])
    assert len(completed) == 1
    assert completed[0].comparison_id == "ab-test_32"
    assert completed[0].status == "analyzed"
    assert completed[0].is_completed is True
