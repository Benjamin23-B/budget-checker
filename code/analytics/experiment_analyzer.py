"""Phase 6 Experiment Intelligence: completed A/B analysis vs proposed test design.

Clearly separates:
1. ``CompletedExperimentAnalysis``: wraps ``comparison_engine.analyze_all_ab_tests``
   with ``status='analyzed'`` and a non-null ``comparison_id``.
2. ``ProposedTestDesign``: forward-looking experiment design with
   ``status='proposed'``, ``comparison_id=None``, ``is_completed=False``,
   hypothesis, arms, varied/held_fixed, metrics, decision rule, evidence gap,
   and optional budget/deadline feasibility parsed from ``request.question``.

Enforces that proposed tests are never marked ``'analyzed'`` and are never
treated as completed evidence for rollout funding.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any, Literal, Optional, Sequence, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from code.analytics.comparison_engine import (
    ComparisonResult,
    analyze_all_ab_tests,
)
from code.schemas import (
    ABTestRecord,
    AdLimit,
    AdVariant,
    CaseScope,
    ComparisonItem,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)

# ---------------------------------------------------------------------------
# Pricing & Deadline Parsing Patterns
# ---------------------------------------------------------------------------

_ARM_COST_RE = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)(?:[\s-]+of[\s-]+media)?[\s-]+(?:for\s+each\s+arm|per[\s-]+arm|each\s+arm)",
    re.IGNORECASE,
)

_ONE_TIME_FEE_RE = re.compile(
    r"(?:one[\s-]+time\s+\$\s*(\d+(?:\.\d+)?)\s*(?:setup|production|editing|creative)?\s*fee"
    r"|\$\s*(\d+(?:\.\d+)?)\s*(?:one[\s-]+time\s+)?(?:setup|production|editing|creative)\s*fee"
    r"|one[\s-]+time\s+(?:setup|production|editing|creative)?\s*fee\s*(?:of\s+)?\$\s*(\d+(?:\.\d+)?))",
    re.IGNORECASE,
)

_DEADLINE_RE = re.compile(
    r"(?:settle|settled\s+result|results?)\s+by\s+([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?)",
    re.IGNORECASE,
)


def _format_number_or_float(value: float) -> float | int:
    """Return int when value is an exact whole number for clean JSON output."""
    if float(value).is_integer():
        return int(value)
    return round(float(value), 2)


# ---------------------------------------------------------------------------
# Structured Models
# ---------------------------------------------------------------------------


class ExperimentPricingSpec(BaseModel):
    """Parsed or explicit pricing specification for a proposed A/B test."""

    arm_cost_usd: float = Field(ge=0.0)
    num_arms: int = Field(default=2, ge=2)
    one_time_fee_usd: float = Field(default=0.0, ge=0.0)
    total_estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    source_text: Optional[str] = None

    @model_validator(mode="after")
    def _compute_total(self) -> ExperimentPricingSpec:
        expected = round(self.arm_cost_usd * self.num_arms + self.one_time_fee_usd, 2)
        if self.total_estimated_cost_usd is None:
            self.total_estimated_cost_usd = expected
        return self


class ExperimentDeadlineSpec(BaseModel):
    """Parsed or explicit deadline specification for a proposed A/B test."""

    deadline_date: date
    delivery_days: int = Field(default=1, ge=1)
    reporting_window_days: int = Field(default=0, ge=0)
    start_date: Optional[date] = None
    earliest_settle_date: Optional[date] = None
    source_text: Optional[str] = None


class CompletedExperimentAnalysis(BaseModel):
    """Completed A/B experiment analysis backed by ``ab_tests.sqlite`` evidence."""

    status: Literal["analyzed"] = "analyzed"
    comparison_id: str
    is_completed: Literal[True] = True
    usable_for_rollout_funding: bool
    comparison_result: ComparisonResult
    finding: str

    @field_validator("comparison_id")
    @classmethod
    def _require_non_empty_comparison_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("CompletedExperimentAnalysis requires a non-null, non-empty comparison_id.")
        return v

    @model_validator(mode="after")
    def _validate_completed_status(self) -> CompletedExperimentAnalysis:
        if self.comparison_result.status != "analyzed":
            raise ValueError(
                f"CompletedExperimentAnalysis requires comparison_result.status == 'analyzed', "
                f"got {self.comparison_result.status!r}."
            )
        return self

    def to_comparison_item(self, finding: Optional[str] = None) -> ComparisonItem:
        """Serialize to schema-valid ``ComparisonItem`` for ``comparisons_json``."""
        return self.comparison_result.to_comparison_item(finding=finding or self.finding)

    def to_output_dict(self, finding: Optional[str] = None) -> dict[str, Any]:
        """Serialize to dict matching ``dataset/output_json.md`` for analyzed tests."""
        item = self.to_comparison_item(finding=finding)
        return {
            "status": "analyzed",
            "comparison_id": item.comparison_id,
            "arms": item.arms,
            "varied": item.varied,
            "held_fixed": item.held_fixed,
            "finding": item.finding,
        }


class ProposedTestDesign(BaseModel):
    """Forward-looking proposed A/B test design (never completed evidence)."""

    status: Literal["proposed"] = "proposed"
    comparison_id: None = None
    is_completed: Literal[False] = False
    usable_for_rollout_funding: Literal[False] = False

    hypothesis: str
    control_arm: str
    treatment_arm: str
    varied: list[str]
    held_fixed: list[str]
    primary_metric: str
    protected_secondary_metric: str
    decision_rule: str
    evidence_gap: str

    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    pricing: Optional[ExperimentPricingSpec] = None
    deadline_spec: Optional[ExperimentDeadlineSpec] = None

    @field_validator("varied", "held_fixed")
    @classmethod
    def _non_empty_list(cls, v: list[str]) -> list[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError("ProposedTestDesign requires non-empty varied and held_fixed lists.")
        return cleaned

    @model_validator(mode="after")
    def _enforce_proposed_invariants(self) -> ProposedTestDesign:
        if self.status != "proposed":
            raise ValueError("ProposedTestDesign must always have status='proposed'.")
        if self.comparison_id is not None:
            raise ValueError("ProposedTestDesign must always have comparison_id=None.")
        if self.is_completed is not False:
            raise ValueError("ProposedTestDesign must always have is_completed=False.")
        if self.usable_for_rollout_funding is not False:
            raise ValueError("ProposedTestDesign can never be used as completed rollout funding evidence.")
        return self

    def to_comparison_item(self) -> ComparisonItem:
        """Serialize to schema-valid ``ComparisonItem`` for ``comparisons_json``."""
        kwargs: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [self.control_arm, self.treatment_arm],
            "varied": self.varied,
            "held_fixed": self.held_fixed,
            "decision_rule": self.decision_rule,
        }
        if self.estimated_cost_usd is not None:
            kwargs["estimated_cost_usd"] = self.estimated_cost_usd
        if self.available_for_test_usd is not None:
            kwargs["available_for_test_usd"] = self.available_for_test_usd
        if self.fits_budget is not None:
            kwargs["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            kwargs["fits_deadline"] = self.fits_deadline
        return ComparisonItem(**kwargs)

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to dict matching ``dataset/output_json.md``.

        Always includes ``comparison_id: None`` and omits optional feasibility
        fields unless pricing / deadline specs are applicable.
        """
        payload: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [self.control_arm, self.treatment_arm],
            "varied": self.varied,
            "held_fixed": self.held_fixed,
            "decision_rule": self.decision_rule,
        }
        if self.estimated_cost_usd is not None:
            payload["estimated_cost_usd"] = _format_number_or_float(self.estimated_cost_usd)
        if self.available_for_test_usd is not None:
            payload["available_for_test_usd"] = _format_number_or_float(self.available_for_test_usd)
        if self.fits_budget is not None:
            payload["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            payload["fits_deadline"] = self.fits_deadline
        return payload


ExperimentArtifact = Union[CompletedExperimentAnalysis, ProposedTestDesign]


# ---------------------------------------------------------------------------
# Parsing & Feasibility Helpers
# ---------------------------------------------------------------------------


def parse_test_pricing_from_question(
    question: str,
    num_arms: int = 2,
) -> Optional[ExperimentPricingSpec]:
    """Extract per-arm media cost and optional one-time fee from ``request.question``.

    Returns ``None`` when no per-arm test pricing is present in the question.
    """
    arm_match = _ARM_COST_RE.search(question)
    if not arm_match:
        return None

    arm_cost = float(arm_match.group(1))
    fee_match = _ONE_TIME_FEE_RE.search(question)
    one_time_fee = 0.0
    matched_texts = [arm_match.group(0)]
    if fee_match:
        fee_val = next((g for g in fee_match.groups() if g is not None), None)
        if fee_val is not None:
            one_time_fee = float(fee_val)
            matched_texts.append(fee_match.group(0))

    total = round(arm_cost * num_arms + one_time_fee, 2)
    return ExperimentPricingSpec(
        arm_cost_usd=arm_cost,
        num_arms=num_arms,
        one_time_fee_usd=one_time_fee,
        total_estimated_cost_usd=total,
        source_text="; ".join(matched_texts),
    )


def _parse_month_day_date(date_str: str, reference_date: date) -> Optional[date]:
    """Parse ``'December 13'`` or ``'February 25, 2026'`` relative to *reference_date*."""
    cleaned = re.sub(r"\s+", " ", date_str.strip().replace(",", ""))
    for fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue

    for fmt in ("%B %d", "%b %d"):
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            candidate = parsed.replace(year=reference_date.year)
            if (reference_date - candidate).days > 180:
                candidate = candidate.replace(year=reference_date.year + 1)
            return candidate
        except ValueError:
            continue
    return None


def parse_test_deadline_from_question(
    question: str,
    as_of: date,
    delivery_days: int = 1,
    reporting_window_days: int = 0,
) -> Optional[ExperimentDeadlineSpec]:
    """Extract a test-result settlement deadline from ``request.question`` when present."""
    match = _DEADLINE_RE.search(question)
    if not match:
        return None

    parsed_date = _parse_month_day_date(match.group(1), as_of)
    if parsed_date is None:
        return None

    earliest_settle = as_of + timedelta(days=delivery_days + reporting_window_days)
    return ExperimentDeadlineSpec(
        deadline_date=parsed_date,
        delivery_days=delivery_days,
        reporting_window_days=reporting_window_days,
        start_date=as_of,
        earliest_settle_date=earliest_settle,
        source_text=match.group(0),
    )


def evaluate_cost_feasibility(
    pricing: ExperimentPricingSpec,
    unallocated_budget_usd: float,
) -> tuple[float, float, bool]:
    """Return ``(estimated_cost_usd, available_for_test_usd, fits_budget)``."""
    estimated = (
        pricing.total_estimated_cost_usd
        if pricing.total_estimated_cost_usd is not None
        else round(pricing.arm_cost_usd * pricing.num_arms + pricing.one_time_fee_usd, 2)
    )
    available = round(max(0.0, float(unallocated_budget_usd)), 2)
    fits = available >= estimated
    return estimated, available, fits


def evaluate_deadline_feasibility(
    deadline_spec: ExperimentDeadlineSpec,
    as_of: date,
) -> tuple[date, bool]:
    """Return ``(earliest_settle_date, fits_deadline)`` comparing delivery + reporting window vs deadline."""
    start = deadline_spec.start_date or as_of
    earliest_settle = start + timedelta(
        days=deadline_spec.delivery_days + deadline_spec.reporting_window_days
    )
    fits = earliest_settle <= deadline_spec.deadline_date
    return earliest_settle, fits


# ---------------------------------------------------------------------------
# Public Phase 6 API
# ---------------------------------------------------------------------------


def analyze_completed_experiments(
    ab_records: Sequence[ABTestRecord],
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    request: MarketingRequest,
    scopes_by_id: Optional[dict[str, CaseScope]] = None,
    ads_by_id: Optional[dict[str, AdVariant]] = None,
    ad_limits: Sequence[AdLimit] = (),
) -> list[CompletedExperimentAnalysis]:
    """Wrap ``comparison_engine.analyze_all_ab_tests`` into ``CompletedExperimentAnalysis`` items.

    Only tests with ``status == 'analyzed'`` and a non-null ``comparison_id``
    are returned as completed experiment analyses.
    """
    raw_results = analyze_all_ab_tests(
        ab_records=ab_records,
        deliveries=deliveries,
        outcome_reports=outcome_reports,
        secondary_reports=secondary_reports,
        request=request,
        scopes_by_id=scopes_by_id,
        ads_by_id=ads_by_id,
        ad_limits=ad_limits,
    )

    completed: list[CompletedExperimentAnalysis] = []
    for res in raw_results:
        if res.status != "analyzed" or not res.comparison_id:
            continue
        completed.append(
            CompletedExperimentAnalysis(
                status="analyzed",
                comparison_id=res.comparison_id,
                usable_for_rollout_funding=bool(
                    res.causal_permitted and res.comparability.is_complete
                ),
                comparison_result=res,
                finding=res.causal_rationale,
            )
        )
    return completed


def build_proposed_test_design(
    request: MarketingRequest,
    hypothesis: str,
    control_arm: str,
    treatment_arm: str,
    varied: Sequence[str],
    held_fixed: Sequence[str],
    decision_rule: str,
    evidence_gap: str,
    unallocated_budget_usd: Optional[float] = None,
    pricing: Optional[ExperimentPricingSpec] = None,
    deadline_spec: Optional[ExperimentDeadlineSpec] = None,
    delivery_days: int = 1,
    reporting_window_days: int = 0,
) -> ProposedTestDesign:
    """Construct a ``ProposedTestDesign`` and compute optional budget/deadline feasibility.

    Parses test pricing and test-result deadlines from ``request.question`` when
    explicit specs are not supplied.
    """
    resolved_pricing = pricing or parse_test_pricing_from_question(request.question)
    resolved_deadline = deadline_spec or parse_test_deadline_from_question(
        request.question,
        as_of=request.as_of,
        delivery_days=delivery_days,
        reporting_window_days=reporting_window_days,
    )

    estimated_cost: Optional[float] = None
    available_for_test: Optional[float] = None
    fits_budget: Optional[bool] = None
    if resolved_pricing is not None:
        if unallocated_budget_usd is not None:
            estimated_cost, available_for_test, fits_budget = evaluate_cost_feasibility(
                resolved_pricing, unallocated_budget_usd
            )
        else:
            estimated_cost = resolved_pricing.total_estimated_cost_usd

    fits_deadline: Optional[bool] = None
    if resolved_deadline is not None:
        earliest_settle, fits_deadline = evaluate_deadline_feasibility(
            resolved_deadline, as_of=request.as_of
        )
        resolved_deadline = resolved_deadline.model_copy(
            update={"earliest_settle_date": earliest_settle}
        )

    protected_secondary = (
        f"{request.secondary_metric} {request.secondary_operator} {request.secondary_limit_pct:g}%"
    )

    return ProposedTestDesign(
        hypothesis=hypothesis,
        control_arm=control_arm,
        treatment_arm=treatment_arm,
        varied=list(varied),
        held_fixed=list(held_fixed),
        primary_metric=request.objective,
        protected_secondary_metric=protected_secondary,
        decision_rule=decision_rule,
        evidence_gap=evidence_gap,
        estimated_cost_usd=estimated_cost,
        available_for_test_usd=available_for_test,
        fits_budget=fits_budget,
        fits_deadline=fits_deadline,
        pricing=resolved_pricing,
        deadline_spec=resolved_deadline,
    )


def filter_completed_evidence_for_rollout(
    experiments: Sequence[ExperimentArtifact],
) -> list[CompletedExperimentAnalysis]:
    """Return only completed, rollout-eligible experiments; never include proposed tests."""
    return [
        exp
        for exp in experiments
        if isinstance(exp, CompletedExperimentAnalysis)
        and exp.status == "analyzed"
        and exp.is_completed
        and exp.usable_for_rollout_funding
    ]


def assert_not_proposed_evidence(experiment: ExperimentArtifact) -> CompletedExperimentAnalysis:
    """Guardrail ensuring a ``ProposedTestDesign`` is never used as completed rollout evidence."""
    if isinstance(experiment, ProposedTestDesign) or experiment.status != "analyzed":
        raise ValueError(
            "Proposed tests are never completed evidence and cannot be used for rollout funding."
        )
    return experiment
