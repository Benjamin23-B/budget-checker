"""Pydantic v2 schemas matching docs/data_dictionary.md and dataset/output_json.md."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Input / Dataset Models
# ---------------------------------------------------------------------------


class MarketingRequest(BaseModel):
    """Row from dataset/marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    """Parsed campaign brief from dataset/campaign_briefs/*.md."""

    campaign_id: str
    title: str
    file_path: Optional[str] = None
    summary: Optional[str] = None
    primary_metric: Optional[str] = None
    qualifying_outcome: Optional[str] = None
    total_budget_usd: Optional[float] = None
    testing_allowance_usd: Optional[float] = None
    decision_deadline_note: Optional[str] = None
    raw_markdown: str = ""


class CaseScope(BaseModel):
    """Row from case_scopes.sqlite -> case_scopes."""

    scope_id: str
    case_id: Optional[str] = None
    country: str
    region: str
    audience: str
    platform: str
    channel: str
    device: str
    os: str
    language: Optional[str] = None
    age_band: str
    eligible: Optional[int] = None
    max_spend_usd: Optional[float] = None


class AdVariant(BaseModel):
    """Row from ads.sqlite -> ads."""

    ad_id: str
    campaign_id: str
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    media_path: Optional[str] = None
    ad_source: str
    brand: str


class DeliveryRecord(BaseModel):
    """Row from delivery_report.sqlite -> delivery_report."""

    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: int
    video_starts: Optional[int] = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    """Row from outcome_reports.sqlite -> outcome_reports."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: Optional[int] = None
    reported_on: date
    settles_on: Optional[date] = None
    measurement_definition: Optional[str] = None


class SecondaryReport(BaseModel):
    """Row from secondary_reports.sqlite -> secondary_reports."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: int
    window_days: int
    reported_on: date
    settles_on: Optional[date] = None


class AdLimit(BaseModel):
    """Row from ad_limits.sqlite -> ad_limits."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float
    remaining_capacity: Optional[int] = None
    effective_on: date
    reported_on: date
    reason: str


class ABTestRecord(BaseModel):
    """Row from ab_tests.sqlite -> ab_tests."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


class VideoSegmentMetric(BaseModel):
    """Row from video_segment_metrics.sqlite -> video_segment_metrics."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: date


# ---------------------------------------------------------------------------
# Output Schema Models (dataset/output.csv & dataset/output_json.md)
# ---------------------------------------------------------------------------

MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


class ScopeRef(BaseModel):
    """Scope reference object used in allocations_json and decision_metrics_json."""

    scope_id: str


class AllocationItem(BaseModel):
    """Single item in allocations_json."""

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class PrimaryMetricReport(BaseModel):
    """Primary objective metric report inside decision_metrics_json."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus


class SecondaryMetricReport(BaseModel):
    """Secondary metric report inside decision_metrics_json."""

    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None


class DecisionMetricItem(BaseModel):
    """Single item in decision_metrics_json."""

    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetricReport
    secondary: SecondaryMetricReport


class CreativeRecommendation(BaseModel):
    """Single item in creative_recommendations_json."""

    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None


class ComparisonItem(BaseModel):
    """Single item in comparisons_json (analyzed or proposed A/B comparison)."""

    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRef(BaseModel):
    """Single item in evidence_refs_json."""

    source_id: str
    detail: str


class CaseOutput(BaseModel):
    """Full output row matching dataset/output.csv columns."""

    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendation] = Field(
        default_factory=list
    )
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRef] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, Any]:
        """Serialize to a flat dict with JSON-encoded *_json columns for CSV output."""
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                [item.model_dump(mode="json") for item in self.allocations_json]
            ),
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decision_metrics_json": json.dumps(
                [item.model_dump(mode="json") for item in self.decision_metrics_json]
            ),
            "creative_recommendations_json": json.dumps(
                [
                    item.model_dump(mode="json")
                    for item in self.creative_recommendations_json
                ]
            ),
            "comparisons_json": json.dumps(
                [item.model_dump(mode="json") for item in self.comparisons_json]
            ),
            "evidence_refs_json": json.dumps(
                [item.model_dump(mode="json") for item in self.evidence_refs_json]
            ),
            "rationale": self.rationale,
        }
