"""Unit and integration tests for EvidenceManager, serializer, csv_writer, and output_validator."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from code.agent.evidence_manager import EvidenceManager, EvidenceRecord
from code.ingestion.csv_loader import (
    load_sample_marketing_requests,
    load_sample_outputs,
)
from code.output.csv_writer import write_output_csv
from code.output.output_validator import validate_output_csv
from code.output.serializer import (
    OUTPUT_COLUMNS,
    serialize_case_output,
    serialize_case_outputs,
    serialize_comparison_item,
)
from code.schemas import (
    ABTestRecord,
    AdLimit,
    AdVariant,
    AllocationItem,
    CaseOutput,
    CaseScope,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    DeliveryRecord,
    EvidenceRef,
    MarketingRequest,
    OutcomeReport,
    PrimaryMetricReport,
    ScopeRef,
    SecondaryMetricReport,
    SecondaryReport,
    VideoSegmentMetric,
)


def _sample_request(as_of: date = date(2025, 6, 7)) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_test",
        campaign_id="camp_test",
        question="Which ad should we fund?",
        as_of=as_of,
        decision_deadline=date(2025, 6, 8),
        budget_usd=180.0,
        objective="cost_per_outcome",
        success_event="fulfilled_order",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _sample_case_output(
    *,
    case_id: str = "case_test",
    allocation_usd: float = 55.0,
    unallocated_budget_usd: float = 125.0,
    evidence_refs: list[EvidenceRef] | None = None,
) -> CaseOutput:
    return CaseOutput(
        case_id=case_id,
        allocations_json=[
            AllocationItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=allocation_usd,
            )
        ],
        unallocated_budget_usd=unallocated_budget_usd,
        decision_metrics_json=[
            DecisionMetricItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                primary=PrimaryMetricReport(
                    name="cost_per_outcome",
                    value=0.0,
                    unit="USD",
                    status="confirmed",
                ),
                secondary=SecondaryMetricReport(
                    name="seven_day_uninstall_rate",
                    value=None,
                    unit="percent",
                    status="pending",
                    operator="<=",
                    limit=10.0,
                    meets_limit=None,
                ),
            )
        ],
        creative_recommendations_json=[
            CreativeRecommendation(
                ad_variant_id="ad_13",
                element="video opening",
                proposed_change="Open with Order ahead.",
                reference="00:03–00:04",
            )
        ],
        comparisons_json=[
            ComparisonItem(
                status="analyzed",
                comparison_id="ab-test_01",
                arms=["arm_01", "arm_02"],
                varied=["video vs text"],
                held_fixed=["copy", "CTA"],
                finding="Text passed.",
            ),
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["control", "treatment"],
                varied=["opening scene"],
                held_fixed=["audience"],
                decision_rule="Switch if CPO improves.",
                estimated_cost_usd=110.0,
                available_for_test_usd=125.0,
                fits_budget=True,
                fits_deadline=False,
            ),
        ],
        evidence_refs_json=(
            evidence_refs
            if evidence_refs is not None
            else [
                EvidenceRef(source_id="case_test", detail="Budget $180"),
                EvidenceRef(source_id="scope_110", detail="Boston scope"),
            ]
        ),
        rationale="Fund ad_12 in Boston.",
    )


class TestEvidenceManager:
    def test_registers_all_record_types_and_deduplicates(self) -> None:
        mgr = EvidenceManager()
        req = _sample_request()
        mgr.register_request(req)
        mgr.register_scope(
            CaseScope(
                scope_id="scope_110",
                case_id="case_test",
                country="US",
                region="MA",
                audience="coffee",
                platform="meta",
                channel="feed",
                device="mobile",
                os="ios",
                age_band="25-34",
                eligible=1,
                max_spend_usd=55.0,
            )
        )
        mgr.register_ad(
            AdVariant(
                ad_id="ad_12",
                campaign_id="camp_test",
                ad_copy="Order ahead",
                cta="Install",
                media_path="media/ad_12.png",
                ad_source="own",
                brand="Brand",
            )
        )
        mgr.register_delivery(
            DeliveryRecord(
                delivery_id="delivery_01",
                scope_id="scope_110",
                delivery_date=date(2025, 6, 1),
                impressions=1000,
                clicks=50,
                interactions=60,
                spend_usd=50.0,
                ad_id="ad_12",
            )
        )
        mgr.register_outcome_report(
            OutcomeReport(
                report_id="outcome-report_01",
                delivery_id="delivery_01",
                event="fulfilled_order",
                stage="outcome",
                count=5,
                reported_on=date(2025, 6, 5),
            )
        )
        mgr.register_secondary_report(
            SecondaryReport(
                report_id="secondary-report_01",
                delivery_id="delivery_01",
                metric="seven_day_uninstall_rate",
                numerator=None,
                denominator=20,
                window_days=7,
                reported_on=date(2025, 6, 6),
                settles_on=date(2025, 6, 8),
            )
        )
        mgr.register_ad_limit(
            AdLimit(
                limit_id="ad-limit_01",
                scope_id="scope_110",
                ad_id="ad_12",
                max_spend_usd=55.0,
                effective_on=date(2025, 6, 5),
                reported_on=date(2025, 6, 5),
                reason="Cap",
            )
        )
        mgr.register_ab_test(
            ABTestRecord(
                comparison_id="ab-test_01",
                arm_id="arm_01",
                delivery_id="delivery_01",
                assignment_method="randomized",
                changed_element="video",
                held_fixed="copy",
                reported_on=date(2025, 6, 6),
            )
        )
        mgr.register_video_segment(
            VideoSegmentMetric(
                segment_report_id="video-segment_01",
                delivery_id="delivery_01",
                segment_start_ms=3000,
                segment_end_ms=4000,
                playbacks_at_start=100,
                playbacks_at_end=80,
                cta_clicks=5,
                reported_on=date(2025, 6, 6),
            )
        )

        # Re-registering same source_id deduplicates
        count_before = len(mgr)
        mgr.register_scope(
            CaseScope(
                scope_id="scope_110",
                case_id="case_test",
                country="US",
                region="MA",
                audience="coffee",
                platform="meta",
                channel="feed",
                device="mobile",
                os="ios",
                age_band="25-34",
                eligible=1,
                max_spend_usd=55.0,
            )
        )
        assert len(mgr) == count_before

        for sid in (
            "case_test",
            "scope_110",
            "ad_12",
            "media/ad_12.png",
            "delivery_01",
            "outcome-report_01",
            "secondary-report_01",
            "ad-limit_01",
            "ab-test_01",
            "video-segment_01",
        ):
            assert sid in mgr

        assert mgr.get("secondary-report_01").cutoff_status == "pending"
        assert mgr.get("secondary-report_01").evidence_kind == "pending"
        assert mgr.get("outcome-report_01").cutoff_status == "available"
        assert mgr.get("outcome-report_01").evidence_kind == "observed"

    def test_cutoff_and_evidence_kind_separation(self) -> None:
        mgr = EvidenceManager(as_of=date(2025, 6, 7))
        mgr.register_outcome_report(
            OutcomeReport(
                report_id="outcome-report_late",
                delivery_id="delivery_01",
                event="fulfilled_order",
                stage="outcome",
                count=10,
                reported_on=date(2025, 6, 8),
            )
        )
        mgr.register_ad_limit(
            AdLimit(
                limit_id="ad-limit_future",
                scope_id="scope_110",
                ad_id="ad_12",
                max_spend_usd=100.0,
                effective_on=date(2025, 6, 9),
                reported_on=date(2025, 6, 7),
                reason="Future cap",
            )
        )
        mgr.register_proposed_or_forecast(
            "forecast_01",
            evidence_kind="forecast",
            detail="Projected net value",
        )

        assert mgr.get("outcome-report_late").cutoff_status == "excluded_after_cutoff"
        assert mgr.get("ad-limit_future").cutoff_status == "excluded_after_cutoff"
        assert len(mgr.excluded_records()) == 2
        assert len(mgr.proposed_or_forecast_records()) == 1
        assert len(mgr.observed_records()) == 2

    def test_validate_evidence_refs_rejects_fabricated_and_excluded_ids(self) -> None:
        mgr = EvidenceManager(as_of=date(2025, 6, 7))
        mgr.register_request(_sample_request())
        mgr.register_outcome_report(
            OutcomeReport(
                report_id="outcome-report_late",
                delivery_id="delivery_01",
                event="fulfilled_order",
                stage="outcome",
                count=10,
                reported_on=date(2025, 6, 8),
            )
        )
        mgr.register_proposed_or_forecast("proposed_test_01", evidence_kind="proposed")

        valid_res = mgr.validate_evidence_refs(
            [EvidenceRef(source_id="case_test", detail="Budget $180")]
        )
        assert valid_res.is_valid

        bad_res = mgr.validate_evidence_refs(
            [
                EvidenceRef(source_id="fabricated_999", detail="Made up"),
                EvidenceRef(source_id="outcome-report_late", detail="After cutoff"),
                EvidenceRef(source_id="proposed_test_01", detail="Not observed"),
            ]
        )
        assert not bad_res.is_valid
        assert bad_res.unknown_source_ids == ["fabricated_999"]
        assert bad_res.excluded_source_ids == ["outcome-report_late"]
        assert len(bad_res.errors) == 3

        with pytest.raises(ValueError, match="fabricated_999"):
            mgr.assert_valid_evidence_refs(
                [EvidenceRef(source_id="fabricated_999", detail="Made up")]
            )


class TestSerializer:
    def test_serialize_case_output_compact_json_null_and_zero(self) -> None:
        case_out = _sample_case_output()
        row = serialize_case_output(case_out)
        assert tuple(row.keys()) == OUTPUT_COLUMNS

        # Compact single-line JSON without spaces after separators
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            assert "\n" not in row[col]
            assert ", " not in row[col]
            assert ": " not in row[col]

        metrics = json.loads(row["decision_metrics_json"])
        assert metrics[0]["primary"]["value"] == 0
        assert metrics[0]["secondary"]["value"] is None
        assert metrics[0]["secondary"]["meets_limit"] is None

        comps = json.loads(row["comparisons_json"])
        # Analyzed comparison omits decision_rule & feasibility fields
        assert "decision_rule" not in comps[0]
        assert "estimated_cost_usd" not in comps[0]
        # Proposed comparison includes comparison_id=null and feasibility fields
        assert comps[1]["comparison_id"] is None
        assert comps[1]["estimated_cost_usd"] == 110
        assert comps[1]["fits_budget"] is True
        assert comps[1]["fits_deadline"] is False

    def test_serialize_empty_lists_and_rejects_nan(self) -> None:
        empty_case = CaseOutput(
            case_id="case_empty",
            allocations_json=[],
            unallocated_budget_usd=0.0,
            decision_metrics_json=[],
            creative_recommendations_json=[],
            comparisons_json=[],
            evidence_refs_json=[],
            rationale="No eligible candidates.",
        )
        row = serialize_case_output(empty_case)
        assert row["allocations_json"] == "[]"
        assert row["decision_metrics_json"] == "[]"
        assert row["creative_recommendations_json"] == "[]"
        assert row["comparisons_json"] == "[]"
        assert row["evidence_refs_json"] == "[]"
        assert row["unallocated_budget_usd"] == 0

        nan_case = empty_case.model_copy(update={"unallocated_budget_usd": float("nan")})
        with pytest.raises(ValueError, match="Invalid unallocated_budget_usd"):
            serialize_case_output(nan_case)

    def test_serialize_comparison_item_omits_none_feasibility(self) -> None:
        proposed_no_pricing = ComparisonItem(
            status="proposed",
            comparison_id=None,
            arms=["a", "b"],
            varied=["hook"],
            held_fixed=["audience"],
            decision_rule="Switch if better.",
        )
        dumped = serialize_comparison_item(proposed_no_pricing)
        assert dumped["comparison_id"] is None
        assert "estimated_cost_usd" not in dumped
        assert "fits_budget" not in dumped
        assert "fits_deadline" not in dumped


class TestCsvWriterAndValidator:
    def test_atomic_utf8_lf_write_and_validate_sample_outputs(
        self, tmp_path: Path
    ) -> None:
        sample_requests = load_sample_marketing_requests()
        sample_outputs = load_sample_outputs()
        out_path = tmp_path / "output.csv"

        written = write_output_csv(sample_outputs, out_path)
        assert written == out_path
        raw = out_path.read_bytes()
        assert b"\r" not in raw
        assert not raw.startswith(b"\xef\xbb\xbf")

        result = validate_output_csv(
            out_path,
            requests=sample_requests,
        )
        assert result.is_valid, f"Unexpected validation errors: {result.errors}"
        assert result.row_count == 37

    def test_validator_catches_bad_header_crlf_nan_and_budget_mismatch(
        self, tmp_path: Path
    ) -> None:
        req = _sample_request()
        case_out = _sample_case_output(
            allocation_usd=55.0,
            unallocated_budget_usd=125.0,
        )
        out_path = tmp_path / "valid.csv"
        write_output_csv([case_out], out_path)

        # Budget mismatch
        bad_budget = validate_output_csv(
            out_path,
            budgets_by_case={"case_test": 200.0},
        )
        assert not bad_budget.is_valid
        assert any("reconciliation" in err for err in bad_budget.errors)

        # CRLF line endings
        crlf_path = tmp_path / "crlf.csv"
        crlf_path.write_bytes(out_path.read_bytes().replace(b"\n", b"\r\n"))
        bad_crlf = validate_output_csv(crlf_path)
        assert not bad_crlf.is_valid
        assert any("LF" in err for err in bad_crlf.errors)

        # NaN inside JSON cell
        nan_row = serialize_case_output(case_out)
        nan_row["allocations_json"] = (
            '[{"ad_variant_id":"ad_12","scope":{"scope_id":"scope_110"},"allocation_usd":NaN}]'
        )
        nan_path = tmp_path / "nan.csv"
        write_output_csv([nan_row], nan_path)
        bad_nan = validate_output_csv(nan_path, requests=[req])
        assert not bad_nan.is_valid
        assert any("NaN" in err for err in bad_nan.errors)

        # Wrong header
        bad_header_path = tmp_path / "bad_header.csv"
        bad_header_path.write_text("case_id,rationale\ncase_test,hi\n", encoding="utf-8")
        bad_header = validate_output_csv(bad_header_path)
        assert not bad_header.is_valid
        assert any("Header mismatch" in err for err in bad_header.errors)
