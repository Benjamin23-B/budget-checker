"""Unit tests for code.observability (trace_logger, token_tracker, cost_tracker)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from code.observability import (
    CaseTrace,
    CostTracker,
    EvidenceTraceSummary,
    ModelPricing,
    TokenTracker,
    TraceLogger,
    sanitize_metadata,
)


def test_sanitize_metadata_redacts_secrets_but_keeps_token_counts() -> None:
    raw = {
        "provider": "google",
        "model_name": "gemini-2.5-flash",
        "api_key": "super-secret-value",
        "GEMINI_API_KEY": "AIzaSyDummyKeyValue12345678901234567",
        "headers": {"Authorization": "Bearer secret-jwt-token-1234567890"},
        "input_tokens": 1200,
        "output_tokens": 350,
        "total_tokens": 1550,
        "note": "leaked AIzaSyAnotherKeyValue123456789012345",
    }
    clean = sanitize_metadata(raw)
    assert clean["api_key"] == "[REDACTED]"
    assert clean["GEMINI_API_KEY"] == "[REDACTED]"
    assert clean["headers"]["Authorization"] == "[REDACTED]"
    assert "[REDACTED]" in clean["note"]
    assert "AIzaSy" not in json.dumps(clean)
    assert clean["input_tokens"] == 1200
    assert clean["output_tokens"] == 350
    assert clean["total_tokens"] == 1550


def test_trace_logger_roundtrip_and_redaction(tmp_path: Path) -> None:
    logger = TraceLogger(traces_dir=tmp_path)
    out_path = logger.log_case(
        "case_01",
        request_input={"case_id": "case_01", "budget_usd": 5000.0},
        retrieved_evidence=EvidenceTraceSummary(
            available_ids=["del_1", "out_1"],
            excluded_after_cutoff_ids=["out_2"],
            pending_ids=["sec_1"],
            cutoff_decisions=[{"source_id": "out_2", "status": "excluded_after_cutoff"}],
        ),
        calculated_metrics=[{"ad_id": "ad_1", "cpo": 6.0}],
        constraint_results=[{"ad_id": "ad_1", "meets_limit": True}],
        comparisons=[{"comparison_id": "cmp_1", "status": "analyzed"}],
        creative_findings=[{"ad_id": "ad_1", "element": "cta"}],
        experiment_findings=[{"comparison_id": "cmp_1", "valid": True}],
        llm_calls=[
            {
                "provider": "google",
                "model_name": "gemini-2.5-flash",
                "input_tokens": 100,
                "output_tokens": 50,
                "api_key": "should-never-appear",
            }
        ],
        optimizer_candidates=[{"ad_id": "ad_1", "eligible": True}],
        optimizer_allocations=[{"ad_variant_id": "ad_1", "allocation_usd": 3000.0}],
        final_plan={"case_id": "case_01", "unallocated_budget_usd": 2000.0},
        validation_errors=[],
        validation_warnings=["sec_1 pending"],
        duration_sec=0.42,
    )

    assert out_path == tmp_path / "case_01.json"
    assert out_path.exists()
    raw_text = out_path.read_text(encoding="utf-8")
    assert "should-never-appear" not in raw_text
    assert '"[REDACTED]"' in raw_text

    loaded = logger.load_trace("case_01")
    assert isinstance(loaded, CaseTrace)
    assert loaded.case_id == "case_01"
    assert loaded.retrieved_evidence.available_ids == ["del_1", "out_1"]
    assert loaded.retrieved_evidence.excluded_after_cutoff_ids == ["out_2"]
    assert loaded.optimizer_allocations == [{"ad_variant_id": "ad_1", "allocation_usd": 3000.0}]
    assert loaded.validation_warnings == ["sec_1 pending"]
    assert logger.list_traces() == [out_path]


def test_trace_logger_rejects_empty_case_id(tmp_path: Path) -> None:
    logger = TraceLogger(traces_dir=tmp_path)
    with pytest.raises(ValueError):
        logger.trace_path("   ")


def test_token_tracker_per_call_per_case_and_per_model(tmp_path: Path) -> None:
    tracker = TokenTracker()
    tracker.register_case("case_offline")
    tracker.record_call(
        case_id="case_01",
        provider="google",
        model_name="gemini-2.5-flash",
        input_tokens=1000,
        output_tokens=250,
        latency_sec=0.5,
        cache_hit=False,
    )
    tracker.record_call(
        case_id="case_01",
        provider="google",
        model_name="gemini-2.5-flash",
        input_tokens=0,
        output_tokens=0,
        latency_sec=0.01,
        cache_hit=True,
    )
    tracker.record_call(
        case_id="case_02",
        provider="google",
        model_name="gemini-2.5-pro",
        input_tokens=2000,
        output_tokens=500,
        latency_sec=1.2,
        cache_hit=False,
        error="rate_limit_retry",
    )

    c1 = tracker.get_case_summary("case_01")
    assert c1.call_count == 2
    assert c1.cache_hits == 1
    assert c1.cache_hit is False
    assert c1.input_tokens == 1000
    assert c1.output_tokens == 250
    assert c1.total_tokens == 1250
    assert c1.errors == []

    c_off = tracker.get_case_summary("case_offline")
    assert c_off.call_count == 0
    assert c_off.total_tokens == 0

    models = tracker.get_model_summaries()
    assert len(models) == 2
    assert models[0].model_name == "gemini-2.5-flash"
    assert models[0].call_count == 2
    assert models[1].model_name == "gemini-2.5-pro"
    assert models[1].error_count == 1

    totals = tracker.get_totals()
    assert totals["case_count"] == 3
    assert totals["call_count"] == 3
    assert totals["cache_hits"] == 1
    assert totals["total_tokens"] == 3750
    assert totals["error_count"] == 1

    # JSON round-trip
    saved = tracker.save_json(tmp_path / "tokens.json")
    reloaded = TokenTracker.load_json(saved)
    assert reloaded.get_totals() == totals


def test_token_tracker_rejects_negative_counts() -> None:
    tracker = TokenTracker()
    with pytest.raises(ValueError):
        tracker.record_call(
            case_id="case_err",
            model_name="gemini-2.5-flash",
            input_tokens=-1,
        )


def test_cost_tracker_and_usage_report_generation(tmp_path: Path) -> None:
    tracker = TokenTracker()
    tracker.register_case("case_01")
    tracker.register_case("case_02")
    tracker.record_call(
        case_id="case_01",
        provider="google",
        model_name="gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=500_000,
        latency_sec=1.0,
    )
    tracker.record_call(
        case_id="case_02",
        provider="custom",
        model_name="custom-model",
        input_tokens=100,
        output_tokens=50,
        latency_sec=0.2,
    )

    cost_tracker = CostTracker(
        pricing={
            "custom-model": ModelPricing(
                provider="custom",
                model_name="custom-model",
                input_cost_per_1m_tokens=1.0,
                output_cost_per_1m_tokens=2.0,
            )
        }
    )
    summary = cost_tracker.summarize(tracker, total_requests=2, run_label="Test Run")
    # gemini-2.5-flash: 1M * $0.30 + 0.5M * $2.50 = $1.55
    # custom-model: 100/1M * $1.00 + 50/1M * $2.00 = $0.0002
    assert summary.total_requests == 2
    assert summary.total_calls == 2
    assert summary.total_tokens == 1_500_150
    assert summary.avg_tokens_per_request == pytest.approx(750_075.0)
    assert summary.total_cost_usd == pytest.approx(1.5502)
    assert summary.avg_cost_per_request == pytest.approx(0.7751)
    assert len(summary.models) == 2

    report_path = cost_tracker.write_usage_report(
        tracker,
        output_path=tmp_path / "evaluation" / "usage_report.md",
        total_requests=2,
        run_label="Test Run",
    )
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "\r\n" not in content
    assert "gemini-2.5-flash" in content
    assert "custom-model" in content
    assert "$1.550200" in content
    assert "Average Tokens per Request" in content
    assert "Estimated Cost per Request (USD)" in content


def test_cost_tracker_zero_calls_never_invents_counts(tmp_path: Path) -> None:
    tracker = TokenTracker()
    tracker.register_case("case_01")
    cost_tracker = CostTracker()
    summary = cost_tracker.summarize(tracker, total_requests=10)
    assert summary.total_calls == 0
    assert summary.total_tokens == 0
    assert summary.total_cost_usd == 0.0
    assert summary.avg_tokens_per_request == 0.0
    assert summary.avg_cost_per_request == 0.0

    report = cost_tracker.render_usage_report_markdown(tracker, total_requests=10)
    assert "No LLM model calls were recorded" in report
    assert "$0.000000" in report
