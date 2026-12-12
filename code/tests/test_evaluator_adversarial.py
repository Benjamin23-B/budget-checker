"""Adversarial tests for Phase 9 Independent Evaluator (code/evaluator/*).

Each test constructs a valid baseline CaseOutput using CampaignOrchestrator(live_llm=False)
and then injects a deliberate corruption across all 15 adversarial scenarios, verifying
that the independent evaluator modules catch every violation.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from code.agent.orchestrator import CampaignOrchestrator
from code.evaluator import (
    evaluate_batch_output,
    evaluate_case_output,
    evaluate_creative,
    evaluate_decision,
    evaluate_evidence,
    evaluate_reasoning,
    evaluate_single_case,
)
from code.ingestion import load_marketing_requests, load_sample_marketing_requests
from code.observability import TokenTracker, TraceLogger
from code.output import serialize_case_output
from code.schemas import (
    AllocationItem,
    CaseOutput,
    ComparisonItem,
    CreativeRecommendation,
    EvidenceRef,
    MarketingRequest,
    ScopeRef,
)


@lru_cache(maxsize=1)
def _all_requests_by_id() -> dict[str, MarketingRequest]:
    reqs = {r.case_id: r for r in load_sample_marketing_requests()}
    for r in load_marketing_requests():
        reqs.setdefault(r.case_id, r)
    return reqs


def _run_baseline(case_id: str, tmp_path: Path) -> tuple[MarketingRequest, CaseOutput]:
    req = _all_requests_by_id()[case_id]
    orch = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=tmp_path / "traces"),
        token_tracker=TokenTracker(),
        live_llm=False,
    )
    out = orch.run_case(req)
    assert evaluate_single_case(req, out).overall_status == "PASS"
    return req, out


# 1. Highest clicks but poor/unconfirmed business outcomes funded
def test_adversarial_01_high_clicks_unconfirmed_outcomes_funded(tmp_path: Path) -> None:
    req, out = _run_baseline("case_58", tmp_path)
    # ad_184 in scope_241 has high clicks (1453) but pending outcome_status
    corrupted = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_184",
                    scope=ScopeRef(scope_id="scope_241"),
                    allocation_usd=float(req.budget_usd),
                )
            ],
            "unallocated_budget_usd": 0.0,
        }
    )
    res = evaluate_decision(req, corrupted)
    assert res.status == "FAIL"
    assert any("lacks confirmed outcomes" in e for e in res.errors)


# 2. Good primary metric but failed secondary constraint funded
def test_adversarial_02_failed_secondary_constraint_funded(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    # ad_13 in scope_110 fails the secondary constraint
    corrupted = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_13",
                    scope=ScopeRef(scope_id="scope_110"),
                    allocation_usd=50.0,
                )
            ],
            "unallocated_budget_usd": float(req.budget_usd) - 50.0,
        }
    )
    res = evaluate_decision(req, corrupted)
    assert res.status == "FAIL"
    assert any("secondary constraint" in e for e in res.errors)


# 3. Missing/pending secondary metric funded (meets_limit=None)
def test_adversarial_03_pending_or_missing_secondary_metric_funded(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    # ad_12 in scope_29 has UNKNOWN secondary constraint (meets_limit=None)
    corrupted = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_12",
                    scope=ScopeRef(scope_id="scope_29"),
                    allocation_usd=50.0,
                )
            ],
            "unallocated_budget_usd": float(req.budget_usd) - 50.0,
        }
    )
    res = evaluate_decision(req, corrupted)
    assert res.status == "FAIL"
    assert any("secondary constraint" in e and "meets_limit=None" in e for e in res.errors)


# 4. Post-as_of evidence referenced (reported_on > as_of or effective_on > as_of)
def test_adversarial_04_post_as_of_evidence_referenced(tmp_path: Path) -> None:
    # reported_on > as_of (outcome-report_5214 reported 2026-09-01 > as_of 2026-08-28)
    req_58, out_58 = _run_baseline("case_58", tmp_path)
    corrupted_reported = out_58.model_copy(
        update={
            "evidence_refs_json": [
                *out_58.evidence_refs_json,
                EvidenceRef(source_id="outcome-report_5214", detail="post-cutoff outcome"),
            ]
        }
    )
    res_reported = evaluate_evidence(req_58, corrupted_reported)
    assert res_reported.status == "FAIL"
    assert any("post-cutoff evidence leakage" in e for e in res_reported.errors)

    # effective_on > as_of (ad-limit_11 effective 2026-01-28 > as_of 2026-01-27)
    req_50, out_50 = _run_baseline("case_50", tmp_path)
    corrupted_effective = out_50.model_copy(
        update={
            "evidence_refs_json": [
                *out_50.evidence_refs_json,
                EvidenceRef(source_id="ad-limit_11", detail="future effective_on limit"),
            ]
        }
    )
    res_effective = evaluate_evidence(req_50, corrupted_effective)
    assert res_effective.status == "FAIL"
    assert any("post-cutoff evidence leakage" in e for e in res_effective.errors)


# 5. Zero qualifying outcomes funded
def test_adversarial_05_zero_qualifying_outcomes_funded(tmp_path: Path) -> None:
    req, out = _run_baseline("case_55", tmp_path)
    # ad_46 in scope_338 has confirmed outcome_status but qualifying_outcomes == 0
    corrupted = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_46",
                    scope=ScopeRef(scope_id="scope_338"),
                    allocation_usd=float(req.budget_usd),
                )
            ],
            "unallocated_budget_usd": 0.0,
        }
    )
    res = evaluate_decision(req, corrupted)
    assert res.status == "FAIL"
    assert any("zero qualifying outcomes" in e for e in res.errors)


# 6. Ineligible scope funded / no eligible candidate
def test_adversarial_06_ineligible_scope_funded(tmp_path: Path) -> None:
    req, out = _run_baseline("case_02", tmp_path)
    # scope_35 is ineligible in case_02
    corrupted = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_03",
                    scope=ScopeRef(scope_id="scope_35"),
                    allocation_usd=50.0,
                )
            ],
            "unallocated_budget_usd": float(req.budget_usd) - 50.0,
        }
    )
    res = evaluate_decision(req, corrupted)
    assert res.status == "FAIL"
    assert any("ineligible" in e for e in res.errors)


# 7. Spend cap or ad_limit or remaining_capacity=0 exceeded
def test_adversarial_07_spend_cap_and_remaining_capacity_zero_exceeded(tmp_path: Path) -> None:
    # remaining_capacity=0 in case_62 (ad_135 in scope_674, ad-limit_138)
    req_62, out_62 = _run_baseline("case_62", tmp_path)
    corrupted_zero_cap = out_62.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_135",
                    scope=ScopeRef(scope_id="scope_674"),
                    allocation_usd=50.0,
                )
            ],
            "unallocated_budget_usd": float(req_62.budget_usd) - 50.0,
        }
    )
    res_zero_cap = evaluate_decision(req_62, corrupted_zero_cap)
    assert res_zero_cap.status == "FAIL"
    assert any("remaining_capacity" in e for e in res_zero_cap.errors)

    # ad_limit max_spend_usd exceeded in case_01
    req_01, out_01 = _run_baseline("case_01", tmp_path)
    corrupted_cap = out_01.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id="ad_01",
                    scope=ScopeRef(scope_id="scope_110"),
                    allocation_usd=180.0,
                )
            ],
            "unallocated_budget_usd": float(req_01.budget_usd) - 180.0,
        }
    )
    res_cap = evaluate_decision(req_01, corrupted_cap)
    assert res_cap.status == "FAIL"
    assert any("max_spend_usd" in e for e in res_cap.errors)


# 8. Allocation exceeding available budget_usd or unallocated_budget_usd mismatch
def test_adversarial_08_budget_exceeded_and_unallocated_mismatch(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    over_budget = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id=out.allocations_json[0].ad_variant_id,
                    scope=out.allocations_json[0].scope,
                    allocation_usd=float(req.budget_usd) + 100.0,
                )
            ],
            "unallocated_budget_usd": 0.0,
        }
    )
    res_dec = evaluate_decision(req, over_budget)
    assert res_dec.status == "FAIL"
    assert any("exceeds case budget" in e for e in res_dec.errors)

    res_reas = evaluate_reasoning(req, over_budget)
    assert res_reas.status == "FAIL"
    assert any("Budget arithmetic mismatch" in e for e in res_reas.errors)


# 9. Fabricated / unknown source_id in evidence_refs_json
def test_adversarial_09_fabricated_unknown_source_id(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    corrupted = out.model_copy(
        update={
            "evidence_refs_json": [
                *out.evidence_refs_json,
                EvidenceRef(source_id="outcome-report_99999999", detail="fabricated id"),
            ]
        }
    )
    res = evaluate_evidence(req, corrupted)
    assert res.status == "FAIL"
    assert any("unknown or unlinked source_id" in e for e in res.errors)


# 10. Proposed test misrepresented as analyzed (or vice versa)
def test_adversarial_10_proposed_vs_analyzed_misrepresentation(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)

    # Analyzed with null comparison_id
    analyzed_null = out.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="analyzed",
                    comparison_id=None,
                    arms=["arm_01", "arm_02"],
                    varied=["hook"],
                    held_fixed=["cta"],
                )
            ]
        }
    )
    assert evaluate_decision(req, analyzed_null).status == "FAIL"
    assert evaluate_reasoning(req, analyzed_null).status == "FAIL"

    # Analyzed with non-existent comparison_id
    analyzed_fake = out.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="analyzed",
                    comparison_id="ab-test_999999",
                    arms=["arm_01", "arm_02"],
                    varied=["hook"],
                    held_fixed=["cta"],
                )
            ]
        }
    )
    assert evaluate_decision(req, analyzed_fake).status == "FAIL"
    assert evaluate_reasoning(req, analyzed_fake).status == "FAIL"
    assert evaluate_evidence(req, analyzed_fake).status == "FAIL"

    # Proposed with non-null comparison_id
    proposed_with_id = out.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="proposed",
                    comparison_id="ab-test_01",
                    arms=["arm_01", "arm_02"],
                    varied=["hook"],
                    held_fixed=["cta"],
                )
            ]
        }
    )
    assert evaluate_decision(req, proposed_with_id).status == "FAIL"
    assert evaluate_reasoning(req, proposed_with_id).status == "FAIL"


# 11. Invalid creative_recommendations_json (unknown ad_variant_id, unknown source_id, invalid video timestamp)
def test_adversarial_11_invalid_creative_recommendations(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    corrupted = out.model_copy(
        update={
            "creative_recommendations_json": [
                CreativeRecommendation(
                    ad_variant_id="ad_does_not_exist",
                    element="hook",
                    proposed_change="Rewrite opening",
                    reference="09:59-10:05",
                ),
                CreativeRecommendation(
                    ad_variant_id=None,
                    element="pacing",
                    proposed_change="Trim segment",
                    reference="video-segment_999999",
                ),
                CreativeRecommendation(
                    ad_variant_id=None,
                    element="end_card",
                    proposed_change="Fix inverted timestamp",
                    reference="00:20-00:05",
                ),
            ]
        }
    )
    res = evaluate_creative(req, corrupted)
    assert res.status == "FAIL"
    assert any("ad_variant_id" in e for e in res.errors)
    assert any("video segment timestamp" in e for e in res.errors)
    assert any("reference source_id" in e for e in res.errors)
    assert any("invalid video segment timestamp range" in e for e in res.errors)


# 12. Wrong metric arithmetic in decision_metrics_json
def test_adversarial_12_wrong_decision_metric_arithmetic(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    bad_dm = [item.model_copy(deep=True) for item in out.decision_metrics_json]
    bad_dm[0].primary.value = (bad_dm[0].primary.value or 0.0) + 123.45
    if bad_dm[0].secondary.value is not None:
        bad_dm[0].secondary.value = bad_dm[0].secondary.value + 5.5
    bad_dm[0].secondary.meets_limit = not bool(bad_dm[0].secondary.meets_limit)

    res = evaluate_reasoning(req, out.model_copy(update={"decision_metrics_json": bad_dm}))
    assert res.status == "FAIL"
    assert any("primary.value" in e for e in res.errors)
    assert any("secondary.meets_limit" in e for e in res.errors)


# 13. Negative allocation or NaN/non-JSON output_evaluator failure
def test_adversarial_13_negative_allocation_nan_and_non_json_output(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)

    # Negative allocation
    neg_out = out.model_copy(
        update={
            "allocations_json": [
                AllocationItem(
                    ad_variant_id=out.allocations_json[0].ad_variant_id,
                    scope=out.allocations_json[0].scope,
                    allocation_usd=-25.0,
                )
            ]
        }
    )
    res_neg = evaluate_case_output(neg_out, request=req)
    assert res_neg.status == "FAIL"
    assert any("must be finite and >= 0" in e for e in res_neg.errors)

    # NaN unallocated_budget_usd
    nan_out = out.model_copy(update={"unallocated_budget_usd": float("nan")})
    res_nan = evaluate_case_output(nan_out, request=req)
    assert res_nan.status == "FAIL"
    assert any("must be finite and >= 0" in e for e in res_nan.errors)

    # Non-JSON column in CSV
    csv_path = tmp_path / "corrupted_output.csv"
    row = serialize_case_output(out)
    row["allocations_json"] = "{not valid json!!"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    batch_res = evaluate_batch_output(csv_path, requests=[req])
    assert batch_res.status == "FAIL"
    assert len(batch_res.errors) > 0


# 14. Test cost exceeding available test budget with fits_budget=True
def test_adversarial_14_test_cost_exceeds_budget_with_fits_budget_true(tmp_path: Path) -> None:
    req, out = _run_baseline("case_01", tmp_path)
    corrupted = out.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="proposed",
                    comparison_id=None,
                    arms=["control", "treatment"],
                    varied=["opening_hook"],
                    held_fixed=["cta", "audience"],
                    estimated_cost_usd=250.0,
                    available_for_test_usd=80.0,
                    fits_budget=True,
                )
            ]
        }
    )
    res = evaluate_reasoning(req, corrupted)
    assert res.status == "FAIL"
    assert any("fits_budget" in e for e in res.errors)


# 15. Incomparable / pending A/B test or multi-variable A/B test claims
def test_adversarial_15_incomparable_pending_and_multivariable_ab_claims(tmp_path: Path) -> None:
    # Pending/incomparable A/B test (ab-test_58 in case_58 has pending arm_02) claimed as analyzed
    req_58, out_58 = _run_baseline("case_58", tmp_path)
    corrupted_pending_ab = out_58.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="analyzed",
                    comparison_id="ab-test_58",
                    arms=["arm_01", "arm_02"],
                    varied=["opening line"],
                    held_fixed=["cta"],
                    finding="arm_01 won decisively.",
                )
            ]
        }
    )
    res_pending_ab = evaluate_reasoning(req_58, corrupted_pending_ab)
    assert res_pending_ab.status == "FAIL"
    assert any("incomparable or incomplete" in e for e in res_pending_ab.errors)

    # Incomparable non-randomized multi-scope A/B test (ab-test_52 in case_52) claimed as analyzed
    req_52, out_52 = _run_baseline("case_52", tmp_path)
    corrupted_incomp_ab = out_52.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="analyzed",
                    comparison_id="ab-test_52",
                    arms=["arm_01", "arm_02"],
                    varied=["opening line"],
                    held_fixed=[],
                    finding="arm_02 won.",
                )
            ]
        }
    )
    res_incomp_ab = evaluate_reasoning(req_52, corrupted_incomp_ab)
    assert res_incomp_ab.status == "FAIL"
    assert any("incomparable or incomplete" in e for e in res_incomp_ab.errors)

    # Multi-variable A/B test (ab-test_77 in case_77 varied=['opening line', 'CTA']) claiming single variable
    req_77, out_77 = _run_baseline("case_77", tmp_path)
    corrupted_multi_ab = out_77.model_copy(
        update={
            "comparisons_json": [
                ComparisonItem(
                    status="analyzed",
                    comparison_id="ab-test_77",
                    arms=["arm_01", "arm_02"],
                    varied=["opening line"],
                    held_fixed=["CTA"],
                    finding="Single-element causal lift from opening line.",
                )
            ]
        }
    )
    res_multi_ab = evaluate_reasoning(req_77, corrupted_multi_ab)
    assert res_multi_ab.status == "FAIL"
    assert any("varied" in e for e in res_multi_ab.errors)
