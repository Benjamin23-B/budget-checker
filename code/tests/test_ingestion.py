"""Tests for CSV ingestion, campaign brief loading, and data validation."""

from __future__ import annotations

import csv
from pathlib import Path

from code.config import MARKETING_REQUESTS_CSV, SAMPLE_MARKETING_REQUESTS_CSV
from code.ingestion import (
    REQUIRED_REQUEST_COLUMNS,
    load_campaign_brief,
    load_campaign_briefs,
    load_marketing_requests,
    load_sample_marketing_requests,
    load_sample_outputs,
    validate_marketing_requests,
    validate_request_records,
    validate_requests_csv,
    validate_sample_marketing_requests,
)
from code.schemas import CampaignBrief, CaseOutput, MarketingRequest


def test_load_marketing_requests_500_rows() -> None:
    requests = load_marketing_requests()
    assert len(requests) == 500
    assert all(isinstance(r, MarketingRequest) for r in requests)
    assert len({r.case_id for r in requests}) == 500
    assert requests[0].case_id == "case_36"


def test_load_sample_marketing_requests_37_rows() -> None:
    requests = load_sample_marketing_requests()
    assert len(requests) == 37
    assert all(isinstance(r, MarketingRequest) for r in requests)
    assert len({r.case_id for r in requests}) == 37
    assert requests[0].case_id == "case_01"


def test_load_sample_outputs_37_rows() -> None:
    outputs = load_sample_outputs()
    assert len(outputs) == 37
    assert all(isinstance(o, CaseOutput) for o in outputs)
    assert outputs[0].case_id == "case_01"
    assert len(outputs[0].allocations_json) > 0
    assert len(outputs[0].decision_metrics_json) > 0


def test_load_campaign_briefs_30_briefs() -> None:
    briefs = load_campaign_briefs()
    assert len(briefs) == 30
    assert all(isinstance(b, CampaignBrief) for b in briefs.values())
    for cid, brief in briefs.items():
        assert brief.campaign_id == cid
        assert brief.title
        assert brief.raw_markdown
        assert brief.file_path is not None
        loaded_single = load_campaign_brief(Path(brief.file_path))
        assert loaded_single.campaign_id == cid


def test_validate_real_datasets() -> None:
    res_full = validate_marketing_requests()
    assert res_full.is_valid, res_full.errors
    assert res_full.row_count == 500
    assert res_full.errors == []

    res_sample = validate_sample_marketing_requests()
    assert res_sample.is_valid, res_sample.errors
    assert res_sample.row_count == 37
    assert res_sample.errors == []

    records_res = validate_request_records(load_sample_marketing_requests(), expected_rows=37)
    assert records_res.is_valid, records_res.errors


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _sample_row(**overrides: str) -> dict[str, str]:
    base = {
        "case_id": "case_test_1",
        "campaign_id": "campaign_01",
        "question": "How should we allocate budget?",
        "as_of": "2026-06-05",
        "decision_deadline": "2026-06-20",
        "budget_usd": "1000.0",
        "objective": "cost_per_outcome",
        "success_event": "purchase",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "bounce_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "20.0",
    }
    base.update(overrides)
    return base


def test_validator_rejects_missing_columns(tmp_path: Path) -> None:
    cols = [c for c in REQUIRED_REQUEST_COLUMNS if c != "budget_usd"]
    row = {k: v for k, v in _sample_row().items() if k != "budget_usd"}
    csv_path = _write_csv(tmp_path / "missing_col.csv", cols, [row])
    res = validate_requests_csv(csv_path)
    assert not res.is_valid
    assert any("budget_usd" in err for err in res.errors)


def test_validator_rejects_invalid_values(tmp_path: Path) -> None:
    rows = [
        _sample_row(case_id="dup_case", as_of="not-a-date", budget_usd="-5"),
        _sample_row(
            case_id="dup_case",
            decision_deadline="2026-99-99",
            objective="bad_obj",
            secondary_operator="!=",
        ),
    ]
    csv_path = _write_csv(tmp_path / "invalid.csv", list(REQUIRED_REQUEST_COLUMNS), rows)
    res = validate_requests_csv(csv_path, expected_rows=3)
    assert not res.is_valid
    assert any("duplicate case_id" in err for err in res.errors)
    assert any("as_of" in err for err in res.errors)
    assert any("decision_deadline" in err for err in res.errors)
    assert any("budget_usd" in err for err in res.errors)
    assert any("objective" in err for err in res.errors)
    assert any("secondary_operator" in err for err in res.errors)
    assert any("Expected 3 rows" in err for err in res.errors)


def test_validator_missing_file(tmp_path: Path) -> None:
    res = validate_requests_csv(tmp_path / "does_not_exist.csv")
    assert not res.is_valid
    assert res.row_count == 0
    assert MARKETING_REQUESTS_CSV.is_file()
    assert SAMPLE_MARKETING_REQUESTS_CSV.is_file()
