"""Deterministic constraint engine for evaluating candidate (ad_id, scope_id) pairs.

Evaluates every candidate against:
1. Scope eligibility (``case_scopes.eligible == 1``)
2. Secondary metric constraint (``<=`` or ``>=`` against ``secondary_limit_pct``)
   with tri-state status: ``PASS``, ``FAIL``, or ``UNKNOWN`` (pending/unavailable).
3. Scope spend cap (``case_scopes.max_spend_usd``)
4. Ad-level spend cap and fulfillment capacity (``ad_limits.max_spend_usd``,
   ``ad_limits.remaining_capacity``), filtered by ``reported_on <= as_of`` and
   ``effective_on <= as_of``.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from code.repositories import (
    get_ad_limits,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_secondary_by_deliveries,
)
from code.schemas import (
    AdLimit,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    SecondaryMetricReport,
    SecondaryReport,
)

ConstraintStatus = Literal["PASS", "FAIL", "UNKNOWN"]


class ScopeEligibilityResult(BaseModel):
    """Evaluation of ``case_scopes.eligible`` for a scope."""

    scope_id: str
    eligible: Optional[int] = None
    status: ConstraintStatus
    source_ids: list[str] = Field(default_factory=list)


class SecondaryConstraintResult(BaseModel):
    """Tri-state evaluation of a candidate's secondary metric constraint."""

    metric: str
    value: Optional[float] = None
    threshold: float
    comparator: Literal["<=", ">="]
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: Optional[int] = None
    settles_on: Optional[date] = None
    metric_status: MetricStatus
    status: ConstraintStatus
    meets_limit: Optional[bool] = None
    source_ids: list[str] = Field(default_factory=list)

    def to_secondary_metric_report(self, unit: str = "percent") -> SecondaryMetricReport:
        """Convert to the output ``SecondaryMetricReport`` schema."""
        rounded = round(self.value, 2) if self.value is not None else None
        return SecondaryMetricReport(
            name=self.metric,
            value=rounded,
            unit=unit,
            status=self.metric_status,
            operator=self.comparator,
            limit=self.threshold,
            meets_limit=self.meets_limit,
        )


class SpendCapResult(BaseModel):
    """Evaluation of scope-level and ad-level spend caps and fulfillment capacity."""

    scope_id: str
    ad_id: str
    scope_max_spend_usd: Optional[float] = None
    ad_max_spend_usd: Optional[float] = None
    effective_max_spend_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    status: ConstraintStatus
    active_limit_id: Optional[str] = None
    limit_reason: Optional[str] = None
    source_ids: list[str] = Field(default_factory=list)


class CandidateConstraintEvaluation(BaseModel):
    """Combined constraint evaluation for a single ``(ad_id, scope_id)`` candidate."""

    ad_id: str
    scope_id: str
    eligibility: ScopeEligibilityResult
    secondary: SecondaryConstraintResult
    spend_cap: SpendCapResult
    overall_status: ConstraintStatus
    is_allocatable: bool
    max_allocatable_usd: Optional[float] = None
    source_ids: list[str] = Field(default_factory=list)


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def evaluate_scope_eligibility(scope: CaseScope) -> ScopeEligibilityResult:
    """Evaluate whether *scope* is eligible (``eligible == 1``)."""
    if scope.eligible == 1:
        status: ConstraintStatus = "PASS"
    elif scope.eligible == 0:
        status = "FAIL"
    else:
        status = "UNKNOWN"

    return ScopeEligibilityResult(
        scope_id=scope.scope_id,
        eligible=scope.eligible,
        status=status,
        source_ids=[scope.scope_id],
    )


def evaluate_secondary_constraint(
    reports: Sequence[SecondaryReport],
    metric: str,
    operator: Literal["<=", ">="],
    limit_pct: float,
    as_of: date,
) -> SecondaryConstraintResult:
    """Evaluate a secondary metric constraint with tri-state output.

    Deduplicates multiple reports for the same ``delivery_id`` by keeping the
    latest report (by ``reported_on``, ``report_id``) with ``reported_on <= as_of``.
    Never treats ``pending`` or ``unavailable`` as ``PASS``.
    """
    latest_by_delivery: dict[str, SecondaryReport] = {}
    for report in reports:
        if report.metric != metric or report.reported_on > as_of:
            continue
        prev = latest_by_delivery.get(report.delivery_id)
        if prev is None or (report.reported_on, report.report_id) > (
            prev.reported_on,
            prev.report_id,
        ):
            latest_by_delivery[report.delivery_id] = report

    active_reports = sorted(
        latest_by_delivery.values(), key=lambda r: (r.reported_on, r.report_id)
    )
    if not active_reports:
        return SecondaryConstraintResult(
            metric=metric,
            value=None,
            threshold=limit_pct,
            comparator=operator,
            numerator=None,
            denominator=None,
            window_days=None,
            settles_on=None,
            metric_status="unavailable",
            status="UNKNOWN",
            meets_limit=None,
            source_ids=[],
        )

    source_ids = [r.report_id for r in active_reports]
    total_denominator = sum(r.denominator for r in active_reports)
    window_days = max(r.window_days for r in active_reports)

    pending_reports = [r for r in active_reports if r.numerator is None]
    if pending_reports:
        settle_dates = [r.settles_on for r in pending_reports if r.settles_on is not None]
        settles_on = max(settle_dates) if settle_dates else None
        return SecondaryConstraintResult(
            metric=metric,
            value=None,
            threshold=limit_pct,
            comparator=operator,
            numerator=None,
            denominator=total_denominator,
            window_days=window_days,
            settles_on=settles_on,
            metric_status="pending",
            status="UNKNOWN",
            meets_limit=None,
            source_ids=source_ids,
        )

    if total_denominator <= 0:
        return SecondaryConstraintResult(
            metric=metric,
            value=None,
            threshold=limit_pct,
            comparator=operator,
            numerator=0,
            denominator=total_denominator,
            window_days=window_days,
            settles_on=None,
            metric_status="unavailable",
            status="UNKNOWN",
            meets_limit=None,
            source_ids=source_ids,
        )

    total_numerator = sum(r.numerator for r in active_reports if r.numerator is not None)
    value_pct = (total_numerator / total_denominator) * 100.0

    if operator == "<=":
        meets_limit = value_pct <= limit_pct
    else:
        meets_limit = value_pct >= limit_pct

    return SecondaryConstraintResult(
        metric=metric,
        value=value_pct,
        threshold=limit_pct,
        comparator=operator,
        numerator=total_numerator,
        denominator=total_denominator,
        window_days=window_days,
        settles_on=None,
        metric_status="confirmed",
        status="PASS" if meets_limit else "FAIL",
        meets_limit=meets_limit,
        source_ids=source_ids,
    )


def evaluate_spend_cap(
    scope: CaseScope,
    ad_id: str,
    ad_limits: Sequence[AdLimit],
    as_of: date,
) -> SpendCapResult:
    """Evaluate scope-level and ad-level spend caps and remaining capacity."""
    applicable_limits = [
        lim
        for lim in ad_limits
        if lim.scope_id == scope.scope_id
        and lim.ad_id == ad_id
        and lim.reported_on <= as_of
        and lim.effective_on <= as_of
    ]
    applicable_limits.sort(key=lambda l: (l.effective_on, l.reported_on, l.limit_id))
    active_limit = applicable_limits[-1] if applicable_limits else None

    scope_cap = scope.max_spend_usd
    ad_cap = active_limit.max_spend_usd if active_limit is not None else None
    remaining_capacity = (
        active_limit.remaining_capacity if active_limit is not None else None
    )

    caps = [c for c in (scope_cap, ad_cap) if c is not None]
    effective_cap = min(caps) if caps else None

    source_ids: list[str] = []
    if scope_cap is not None:
        source_ids.append(scope.scope_id)
    if active_limit is not None:
        source_ids.append(active_limit.limit_id)

    cap_exhausted = effective_cap is not None and effective_cap <= 0.0
    capacity_exhausted = remaining_capacity is not None and remaining_capacity <= 0
    status: ConstraintStatus = "FAIL" if (cap_exhausted or capacity_exhausted) else "PASS"

    return SpendCapResult(
        scope_id=scope.scope_id,
        ad_id=ad_id,
        scope_max_spend_usd=scope_cap,
        ad_max_spend_usd=ad_cap,
        effective_max_spend_usd=effective_cap,
        remaining_capacity=remaining_capacity,
        status=status,
        active_limit_id=active_limit.limit_id if active_limit is not None else None,
        limit_reason=active_limit.reason if active_limit is not None else None,
        source_ids=source_ids,
    )


def evaluate_candidate_constraints(
    ad_id: str,
    scope: CaseScope,
    request: MarketingRequest,
    secondary_reports: Sequence[SecondaryReport],
    ad_limits: Sequence[AdLimit],
) -> CandidateConstraintEvaluation:
    """Evaluate all constraints for a single ``(ad_id, scope_id)`` candidate."""
    eligibility = evaluate_scope_eligibility(scope)
    secondary = evaluate_secondary_constraint(
        reports=secondary_reports,
        metric=request.secondary_metric,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        as_of=request.as_of,
    )
    spend_cap = evaluate_spend_cap(
        scope=scope,
        ad_id=ad_id,
        ad_limits=ad_limits,
        as_of=request.as_of,
    )

    statuses = (eligibility.status, secondary.status, spend_cap.status)
    if "FAIL" in statuses:
        overall_status: ConstraintStatus = "FAIL"
    elif "UNKNOWN" in statuses:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    is_allocatable = overall_status == "PASS"
    if not is_allocatable:
        max_allocatable: Optional[float] = 0.0
    elif spend_cap.effective_max_spend_usd is not None:
        max_allocatable = min(spend_cap.effective_max_spend_usd, request.budget_usd)
    else:
        max_allocatable = request.budget_usd

    combined_sources = _dedupe_preserve_order(
        [*eligibility.source_ids, *secondary.source_ids, *spend_cap.source_ids]
    )

    return CandidateConstraintEvaluation(
        ad_id=ad_id,
        scope_id=scope.scope_id,
        eligibility=eligibility,
        secondary=secondary,
        spend_cap=spend_cap,
        overall_status=overall_status,
        is_allocatable=is_allocatable,
        max_allocatable_usd=max_allocatable,
        source_ids=combined_sources,
    )


def evaluate_case_constraints(
    request: MarketingRequest,
    scopes: Sequence[CaseScope] | None = None,
    deliveries: Sequence[DeliveryRecord] | None = None,
    secondary_reports: Sequence[SecondaryReport] | None = None,
    ad_limits: Sequence[AdLimit] | None = None,
) -> list[CandidateConstraintEvaluation]:
    """Evaluate all candidate ``(ad_id, scope_id)`` pairs for *request*.

    When optional inputs are omitted, loads them from the read-only SQLite
    repositories filtered by ``request.as_of``.
    """
    resolved_scopes = (
        list(scopes) if scopes is not None else get_case_scopes(request.case_id)
    )
    scope_by_id = {s.scope_id: s for s in resolved_scopes}
    scope_ids = list(scope_by_id.keys())
    if not scope_ids:
        return []

    resolved_deliveries = (
        [d for d in deliveries if d.delivery_date <= request.as_of and d.scope_id in scope_by_id]
        if deliveries is not None
        else get_deliveries_by_scopes(scope_ids, request.as_of)
    )
    delivery_ids = [d.delivery_id for d in resolved_deliveries]

    resolved_secondary = (
        list(secondary_reports)
        if secondary_reports is not None
        else get_secondary_by_deliveries(delivery_ids, request.as_of)
    )
    resolved_limits = (
        list(ad_limits)
        if ad_limits is not None
        else get_ad_limits(scope_ids, request.as_of)
    )

    reports_by_delivery: dict[str, list[SecondaryReport]] = {}
    for rep in resolved_secondary:
        reports_by_delivery.setdefault(rep.delivery_id, []).append(rep)

    deliveries_by_pair: dict[tuple[str, str], list[DeliveryRecord]] = {}
    for deliv in resolved_deliveries:
        deliveries_by_pair.setdefault((deliv.ad_id, deliv.scope_id), []).append(deliv)

    candidate_pairs: set[tuple[str, str]] = set(deliveries_by_pair.keys())
    for lim in resolved_limits:
        if (
            lim.scope_id in scope_by_id
            and lim.reported_on <= request.as_of
            and lim.effective_on <= request.as_of
        ):
            candidate_pairs.add((lim.ad_id, lim.scope_id))

    results: list[CandidateConstraintEvaluation] = []
    for ad_id, scope_id in sorted(candidate_pairs, key=lambda pair: (pair[1], pair[0])):
        scope = scope_by_id[scope_id]
        pair_deliveries = deliveries_by_pair.get((ad_id, scope_id), [])
        pair_reports: list[SecondaryReport] = []
        for deliv in pair_deliveries:
            pair_reports.extend(reports_by_delivery.get(deliv.delivery_id, []))

        results.append(
            evaluate_candidate_constraints(
                ad_id=ad_id,
                scope=scope,
                request=request,
                secondary_reports=pair_reports,
                ad_limits=resolved_limits,
            )
        )

    return results
