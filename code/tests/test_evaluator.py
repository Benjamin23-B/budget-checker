"""Tests for Phase 9 Independent Evaluator modules and CLI integration."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from code.agent.orchestrator import CampaignOrchestrator
from code.evaluation.main import main as eval_cli_main
from code.evaluator import (
    evaluate_batch_output,
    evaluate_case_output,
    evaluate_creative,
    evaluate_decision,
    evaluate_evidence,
    evaluate_reasoning,
    evaluate_single_case,
    run_evaluation,
)
from code.ingestion import load_sample_marketing_requests
from code.main import main as cli_main
from code.observability import TokenTracker, TraceLogger
from code.output import write_output_csv
from code.repositories import (
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
)
from code.schemas import (
    AllocationItem,
    ComparisonItem,
    CreativeRecommendation,
    EvidenceRef,
    ScopeRef,
)


def _generate_case_01_output(tmp_path: Path):
    samples = load_sample_marketing_requests()
    case_01 = next(r for r in samples if r.case_id == "case_01")
    orch = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=tmp_path / "traces"),
        token_tracker=TokenTracker(),
        live_llm=False,
    )
    return case_01, orch.run_case(case_01)


def test_evaluators_pass_on_valid_case_01(tmp_path: Path) -> None:
    req, out = _generate_case_01_output(tmp_path)
    assert evaluate_evidence(req, out).status == "PASS"
    assert evaluate_reasoning(req, out).status == "PASS"
    assert evaluate_decision(req, out).status == "PASS"
    assert evaluate_creative(req, out).status == "PASS"
    assert evaluate_case_output(out, request=req).status == "PASS"

    verdict = evaluate_single_case(req, out)
    assert verdict.overall_status == "PASS"
    assert verdict.errors == []


def test_evidence_evaluator_catches_unknown_and_post_cutoff_source_ids(tmp_path: Path) -> None:
    req, out = _generate_case_01_output(tmp_path)

    # Unknown source_id
    bad_unknown = out.model_copy(
        update={
            "evidence_refs_json": [
                *out.evidence_refs_json,
                EvidenceRef(source_id="delivery_999999", detail="fabricated"),
            ]
        }
    )
    res_unknown = evaluate_evidence(req, bad_unknown)
    assert res_unknown.status == "FAIL"
    assert any("unknown or unlinked" in e for e in res_unknown.errors)

    # Post-cutoff source_id (find a real record with reported_on > req.as_of)
    scopes = get_case_scopes(req.case_id)
    all_deliveries = get_deliveries_by_scopes([s.scope_id for s in scopes], date(9999, 12, 31))
    all_outcomes = get_outcomes_by_deliveries(
        [d.delivery_id for d in all_deliveries], date(9999, 12, 31)
    )
    post_outcome = next((o for o in all_outcomes if o.reported_on > req.as_of), None)
    if post_outcome is not None:
        bad_leak = out.model_copy(
            update={
                "evidence_refs_json": [
                    *out.evidence_refs_json,
                    EvidenceRef(source_id=post_outcome.report_id, detail="post-cutoff"),
                ]
            }
        )
        res_leak = evaluate_evidence(req, bad_leak)
        assert res_leak.status == "FAIL"
        assert any("post-cutoff" in e for e in res_leak.errors)


def test_reasoning_evaluator_catches_budget_and_metric_errors(tmp_path: Path) -> None:
    req, out = _generate_case_01_output(tmp_path)

    # Budget mismatch
    bad_budget = out.model_copy(update={"unallocated_budget_usd": out.unallocated_budget_usd + 10.0})
    res_budget = evaluate_reasoning(req, bad_budget)
    assert res_budget.status == "FAIL"
    assert any("Budget arithmetic mismatch" in e for e in res_budget.errors)

    # Wrong primary metric value
    bad_dm = [item.model_copy(deep=True) for item in out.decision_metrics_json]
    bad_dm[0].primary.value = 999.99
    bad_metrics = out.model_copy(update={"decision_metrics_json": bad_dm})
    res_metrics = evaluate_reasoning(req, bad_metrics)
    assert res_metrics.status == "FAIL"
    assert any("primary.value" in e for e in res_metrics.errors)

    # Proposed test feasibility mismatch
    bad_comp = ComparisonItem(
        status="proposed",
        comparison_id=None,
        arms=["control", "treatment"],
        varied=["hook"],
        held_fixed=["cta"],
        estimated_cost_usd=100.0,
        available_for_test_usd=50.0,
        fits_budget=True,
    )
    res_comp = evaluate_reasoning(req, out.model_copy(update={"comparisons_json": [bad_comp]}))
    assert res_comp.status == "FAIL"
    assert any("fits_budget" in e for e in res_comp.errors)


def test_decision_evaluator_catches_limit_pending_cap_and_proposed_confusion(tmp_path: Path) -> None:
    req, out = _generate_case_01_output(tmp_path)

    # Funding ad_13 in scope_110 (which fails secondary limit) and exceeding cap
    bad_allocs = [
        AllocationItem(
            ad_variant_id="ad_13",
            scope=ScopeRef(scope_id="scope_110"),
            allocation_usd=120.0,
        )
    ]
    res_alloc = evaluate_decision(
        req,
        out.model_copy(update={"allocations_json": bad_allocs, "unallocated_budget_usd": 60.0}),
    )
    assert res_alloc.status == "FAIL"
    assert any("secondary constraint" in e for e in res_alloc.errors)
    assert any("max_spend_usd" in e for e in res_alloc.errors)

    # Proposed test with non-null comparison_id
    bad_comp = ComparisonItem(
        status="proposed",
        comparison_id="ab-test_01",
        arms=["arm_01", "arm_02"],
        varied=["hook"],
        held_fixed=["cta"],
    )
    res_comp = evaluate_decision(req, out.model_copy(update={"comparisons_json": [bad_comp]}))
    assert res_comp.status == "FAIL"
    assert any("proposed test has non-null comparison_id" in e for e in res_comp.errors)


def test_creative_evaluator_validates_timestamps_and_ad_ids(tmp_path: Path) -> None:
    req, out = _generate_case_01_output(tmp_path)

    bad_recs = [
        CreativeRecommendation(
            ad_variant_id="ad_nonexistent",
            element="opening",
            proposed_change="Swap hook",
            reference="09:59-10:05",
        )
    ]
    res = evaluate_creative(req, out.model_copy(update={"creative_recommendations_json": bad_recs}))
    assert res.status == "FAIL"
    assert any("ad_variant_id" in e for e in res.errors)
    assert any("video segment timestamp" in e for e in res.errors)


def test_run_evaluation_and_cli_integration(tmp_path: Path) -> None:
    samples = load_sample_marketing_requests()[:3]
    orch = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=tmp_path / "traces"),
        token_tracker=TokenTracker(),
        live_llm=False,
    )
    batch = orch.run_batch(samples)
    csv_path = tmp_path / "out.csv"
    write_output_csv(batch.outputs, csv_path)
    report_path = tmp_path / "evaluation.md"

    batch_res = evaluate_batch_output(csv_path, requests=samples)
    assert batch_res.status == "PASS"

    report = run_evaluation(
        output_path=csv_path,
        requests=samples,
        report_path=report_path,
    )
    assert report.overall_status == "PASS"
    assert report.passed_count == 3
    assert report.failed_count == 0
    assert report_path.is_file()
    md_text = report_path.read_text(encoding="utf-8")
    assert "case_01" in md_text
    assert "| PASS | PASS | PASS | PASS | PASS | **PASS** |" in md_text

    # Test evaluation CLI entrypoint
    assert eval_cli_main(["--output", str(csv_path), "--report", str(report_path), "--samples"]) in (0, 1)

    # Test main.py evaluate subcommand
    assert cli_main(["evaluate", "--output", str(csv_path)]) in (0, 1)
