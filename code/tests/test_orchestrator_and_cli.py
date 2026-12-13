"""Tests for LLM client, orchestrator pipeline, error isolation, and CLI."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from code.agent.llm_client import (
    GeminiPlannerClient,
    PlannerLLMOutput,
    compute_cache_key,
)
from code.agent.orchestrator import CampaignOrchestrator
from code.ingestion import load_sample_marketing_requests
from code.main import main as cli_main
from code.observability import TokenTracker, TraceLogger
from code.schemas import EvidenceRef, MarketingRequest


def test_llm_client_offline_deterministic_mode(tmp_path: Path) -> None:
    tracker = TokenTracker()
    client = GeminiPlannerClient(
        api_key="",
        cache_dir=tmp_path / "cache",
        token_tracker=tracker,
        live_llm=True,
    )
    assert not client.is_live_enabled
    res = client.generate_plan_synthesis("case_01", {"budget_usd": 180})
    assert res.output is None
    assert res.used_live_llm is False
    assert res.attempts == 0
    assert tracker.get_calls() == []


def test_llm_client_retries_and_disk_cache(tmp_path: Path, monkeypatch) -> None:
    tracker = TokenTracker()
    cache_dir = tmp_path / "llm_cache"
    client = GeminiPlannerClient(
        api_key="dummy-key-for-mock",
        model_name="gemini-2.5-flash",
        cache_dir=cache_dir,
        max_retries=2,
        token_tracker=tracker,
        live_llm=True,
    )

    attempts_seen = 0

    def fake_invoke(user_prompt: str, system_prompt: str):
        nonlocal attempts_seen
        attempts_seen += 1
        if attempts_seen == 1:
            raise RuntimeError("transient error")
        return (
            PlannerLLMOutput(
                rationale="Funded Boston text and Seattle video.",
                additional_evidence_refs=[
                    EvidenceRef(source_id="case_01", detail="Budget $180")
                ],
            ),
            120,
            45,
            165,
        )

    monkeypatch.setattr(client, "_invoke_gemini", fake_invoke)
    monkeypatch.setattr("code.agent.llm_client.time.sleep", lambda _s: None)

    payload = {"case_id": "case_01", "budget_usd": 180}
    res1 = client.generate_plan_synthesis("case_01", payload)
    assert res1.output is not None
    assert res1.used_live_llm is True
    assert res1.cache_hit is False
    assert res1.attempts == 2
    assert res1.total_tokens == 165

    # Second call with identical payload should hit disk cache without calling _invoke_gemini
    res2 = client.generate_plan_synthesis("case_01", payload)
    assert res2.output is not None
    assert res2.cache_hit is True
    assert res2.used_live_llm is False
    assert attempts_seen == 2
    assert res1.cache_key == compute_cache_key(payload, "planner_v1", "gemini-2.5-flash")

    calls = tracker.get_calls("case_01")
    assert len(calls) == 2
    assert calls[0].total_tokens == 165
    assert calls[1].cache_hit is True


def test_orchestrator_run_case_01_deterministic(tmp_path: Path) -> None:
    samples = load_sample_marketing_requests()
    case_01 = next(r for r in samples if r.case_id == "case_01")

    traces_dir = tmp_path / "traces"
    tracker = TokenTracker()
    orchestrator = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=traces_dir),
        token_tracker=tracker,
        live_llm=False,
    )
    out = orchestrator.run_case(case_01)

    assert out.case_id == "case_01"
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in out.allocations_json}
    assert alloc_map == {("ad_13", "scope_29"): 110.0, ("ad_12", "scope_110"): 55.0}
    assert out.unallocated_budget_usd == 15.0
    assert any(c.comparison_id == "ab-test_01" and c.status == "analyzed" for c in out.comparisons_json)
    assert any(c.comparison_id is None and c.status == "proposed" for c in out.comparisons_json)
    assert any(r.ad_variant_id == "ad_13" and r.reference == "00:03\u201300:04" for r in out.creative_recommendations_json)
    assert "2026-06-08" in out.rationale
    assert "\n" not in out.rationale
    assert len(out.evidence_refs_json) > 0

    trace_file = traces_dir / "case_01.json"
    assert trace_file.is_file()
    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace_data["validation_errors"] == []


def test_orchestrator_batch_error_isolation(tmp_path: Path, monkeypatch) -> None:
    samples = load_sample_marketing_requests()[:2]
    bad_req = MarketingRequest(
        case_id="case_bad",
        campaign_id="campaign_01",
        question="broken",
        as_of=date(2026, 1, 1),
        decision_deadline=date(2026, 1, 2),
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="purchase",
        secondary_metric="refund_rate",
        secondary_operator="<=",
        secondary_limit_pct=5.0,
    )

    orchestrator = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=tmp_path / "traces"),
        token_tracker=TokenTracker(),
        live_llm=False,
    )
    orig_run_case = orchestrator.run_case

    def flaky_run_case(req: MarketingRequest):
        if req.case_id == "case_bad":
            raise RuntimeError("simulated case failure")
        return orig_run_case(req)

    monkeypatch.setattr(orchestrator, "run_case", flaky_run_case)

    batch = orchestrator.run_batch([samples[0], bad_req, samples[1]])
    assert batch.total_requests == 3
    assert batch.succeeded_count == 2
    assert batch.failed_count == 1
    assert "case_bad" in batch.failed_cases
    assert (tmp_path / "traces" / "case_bad.json").is_file()


def test_orchestrator_creative_copy_and_carousel_grounding(tmp_path: Path) -> None:
    from code.ingestion.csv_loader import load_marketing_requests

    scored = {r.case_id: r for r in load_marketing_requests()}
    case_303 = scored["case_303"]

    orchestrator = CampaignOrchestrator(
        trace_logger=TraceLogger(traces_dir=tmp_path / "traces"),
        token_tracker=TokenTracker(),
        live_llm=False,
    )
    out = orchestrator.run_case(case_303)
    assert out.case_id == "case_303"
    assert "\n" not in out.rationale
    for rec in out.creative_recommendations_json:
        if rec.reference and rec.reference.startswith("media/"):
            from code.config import DATASET_DIR
            assert (DATASET_DIR / rec.reference).exists()


def test_cli_inspect_validate_and_run_samples(tmp_path: Path) -> None:
    assert cli_main(["inspect-data"]) == 0
    assert cli_main(["validate-data"]) == 0
    out_csv = tmp_path / "sample_out.csv"
    assert cli_main(["run-samples", "--limit", "2", "--output", str(out_csv)]) == 0
    assert out_csv.is_file()
