"""Deterministic capped budget optimizer for marketing allocation decisions.

Generates ``(ad_id, scope_id)`` candidates from repositories, placement metrics,
objective evaluations, and constraint evaluations; strictly filters out
ineligible, unconfirmed, or capped-out candidates with explicit rejection
reasons; ranks eligible candidates by the request objective; and allocates
budget greedily under ad-level, scope-level, and total budget caps without
ever forcing full budget utilization.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from code.analytics.constraint_engine import (
    CandidateConstraintEvaluation,
    ConstraintStatus,
    evaluate_case_constraints,
)
from code.analytics.metrics import PlacementMetrics, aggregate_placement_metrics
from code.analytics.objective_engine import compute_primary_metric
from code.repositories import (
    get_ad_limits,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import (
    AdLimit,
    AllocationItem,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    OutcomeReport,
    PrimaryMetricReport,
    ScopeRef,
    SecondaryReport,
)

_EPS = 1e-9


class CandidateEvaluation(BaseModel):
    """Evaluation and allocation outcome for a single ``(ad_id, scope_id)`` pair."""

    ad_id: str
    scope_id: str
    eligible: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    rejection_reason: Optional[str] = None
    ranking_score: Optional[float] = None
    primary_metric: Optional[PrimaryMetricReport] = None
    secondary_status: MetricStatus = "unavailable"
    secondary_constraint_status: ConstraintStatus = "UNKNOWN"
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    scope_max_spend_usd: Optional[float] = None
    ad_max_spend_usd: Optional[float] = None
    effective_cap_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    allocated_usd: float = 0.0
    source_ids: list[str] = Field(default_factory=list)


class UnallocatedReason(BaseModel):
    """Structured explanation for why budget remained unallocated."""

    code: str
    detail: str
    scope_id: Optional[str] = None
    ad_id: Optional[str] = None
    source_ids: list[str] = Field(default_factory=list)


class DecisionChangeTrigger(BaseModel):
    """Structured condition describing what would change the allocation decision."""

    ad_id: str
    scope_id: str
    blocker: str
    what_would_change: str
    settles_on: Optional[date] = None
    source_ids: list[str] = Field(default_factory=list)


class BudgetOptimizationResult(BaseModel):
    """Complete deterministic budget optimization output."""

    case_id: str
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    budget_usd: float
    allocations: list[AllocationItem] = Field(default_factory=list)
    allocated_budget_usd: float
    unallocated_budget_usd: float
    candidates: list[CandidateEvaluation] = Field(default_factory=list)
    ranked_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    rejected_candidates: list[CandidateEvaluation] = Field(default_factory=list)
    unallocated_reasons: list[UnallocatedReason] = Field(default_factory=list)
    what_would_change_decision: list[DecisionChangeTrigger] = Field(default_factory=list)

    def to_allocations_json(self) -> list[dict[str, object]]:
        """Serialize allocations to JSON-compatible dicts matching output_json.md."""
        return [item.model_dump(mode="json") for item in self.allocations]


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _collect_rejection_reasons(
    constraint: CandidateConstraintEvaluation,
    placement: Optional[PlacementMetrics],
    primary: Optional[PrimaryMetricReport],
    request: MarketingRequest,
) -> list[str]:
    """Collect all explicit exclusion reasons for a candidate."""
    reasons: list[str] = []

    if constraint.eligibility.status == "FAIL":
        reasons.append(
            f"ineligible_scope: scope {constraint.scope_id} has eligible={constraint.eligibility.eligible}"
        )
    elif constraint.eligibility.status == "UNKNOWN":
        reasons.append(
            f"unknown_scope_eligibility: scope {constraint.scope_id} has eligible=None"
        )

    if (
        constraint.spend_cap.remaining_capacity is not None
        and constraint.spend_cap.remaining_capacity <= 0
    ):
        reasons.append(
            f"zero_remaining_capacity: remaining_capacity={constraint.spend_cap.remaining_capacity}"
        )

    if (
        constraint.spend_cap.effective_max_spend_usd is not None
        and constraint.spend_cap.effective_max_spend_usd <= 0.0
    ):
        reasons.append(
            f"zero_spend_cap: effective_max_spend_usd={constraint.spend_cap.effective_max_spend_usd}"
        )

    if constraint.secondary.status == "FAIL":
        val_str = (
            f"{constraint.secondary.value:.2f}%"
            if constraint.secondary.value is not None
            else "None"
        )
        reasons.append(
            f"secondary_constraint_failed: {constraint.secondary.metric} {val_str} "
            f"fails {constraint.secondary.comparator} {constraint.secondary.threshold}%"
        )
    elif constraint.secondary.status == "UNKNOWN":
        settle_note = (
            f" (settles_on={constraint.secondary.settles_on})"
            if constraint.secondary.settles_on is not None
            else ""
        )
        reasons.append(
            f"secondary_constraint_unknown: {constraint.secondary.metric} "
            f"status={constraint.secondary.metric_status}{settle_note}"
        )

    if placement is None:
        reasons.append("no_delivery_data: no deliveries observed up to as_of")
    else:
        if placement.outcome_status != "confirmed":
            settle_note = (
                f" (settles_on={placement.outcome_settles_on})"
                if placement.outcome_settles_on is not None
                else ""
            )
            reasons.append(
                f"primary_outcome_{placement.outcome_status}: "
                f"{request.success_event} status={placement.outcome_status}{settle_note}"
            )
        elif placement.qualifying_outcomes is None or placement.qualifying_outcomes <= 0:
            reasons.append(
                f"zero_qualifying_outcomes: qualifying_outcomes={placement.qualifying_outcomes}"
            )

        if placement.spend_usd <= 0.0:
            reasons.append(f"zero_historical_spend: spend_usd={placement.spend_usd}")

    if primary is not None:
        if primary.status != "confirmed" or primary.value is None:
            if placement is not None and placement.outcome_status == "confirmed":
                reasons.append(f"primary_metric_unavailable: status={primary.status}")
        elif request.objective == "net_value" and primary.value <= 0.0:
            reasons.append(
                f"non_positive_net_value: net_value={primary.value:.2f} <= 0"
            )

    return reasons


def _compute_ranking_score(
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
    placement: PlacementMetrics,
    primary: PrimaryMetricReport,
) -> tuple[float, tuple[float, str, str]]:
    """Return ``(display_score, sort_key)`` for an eligible candidate."""
    outcomes = placement.qualifying_outcomes or 0
    if objective == "cost_per_outcome":
        score = placement.spend_usd / outcomes
        return score, (score, placement.ad_id, placement.scope_id)
    if objective == "max_confirmed_outcomes":
        score = outcomes / placement.spend_usd
        return score, (-score, placement.ad_id, placement.scope_id)
    if objective == "net_value":
        assert primary.value is not None
        score = primary.value / placement.spend_usd
        return score, (-score, placement.ad_id, placement.scope_id)
    raise ValueError(f"Unsupported objective: {objective!r}")


def _build_decision_change_triggers(
    rejected: Sequence[CandidateEvaluation],
    ranked: Sequence[CandidateEvaluation],
    constraint_map: dict[tuple[str, str], CandidateConstraintEvaluation],
    placement_map: dict[tuple[str, str], PlacementMetrics],
    request: MarketingRequest,
    unallocated_budget_usd: float,
) -> list[DecisionChangeTrigger]:
    """Identify actionable conditions that would change the allocation decision."""
    triggers: list[DecisionChangeTrigger] = []

    for cand in rejected:
        key = (cand.ad_id, cand.scope_id)
        constraint = constraint_map[key]
        placement = placement_map.get(key)
        if constraint.eligibility.status != "PASS":
            continue

        if constraint.secondary.status == "UNKNOWN":
            settle = constraint.secondary.settles_on
            settle_msg = f" on {settle}" if settle is not None else ""
            triggers.append(
                DecisionChangeTrigger(
                    ad_id=cand.ad_id,
                    scope_id=cand.scope_id,
                    blocker="secondary_constraint_unknown",
                    what_would_change=(
                        f"Wait for {constraint.secondary.metric} to settle{settle_msg} "
                        f"and confirm {constraint.secondary.comparator} "
                        f"{constraint.secondary.threshold}%."
                    ),
                    settles_on=settle,
                    source_ids=cand.source_ids,
                )
            )
        elif placement is not None and placement.outcome_status in (
            "pending",
            "partial_window",
            "unavailable",
        ):
            settle = placement.outcome_settles_on
            settle_msg = f" on {settle}" if settle is not None else ""
            triggers.append(
                DecisionChangeTrigger(
                    ad_id=cand.ad_id,
                    scope_id=cand.scope_id,
                    blocker=f"primary_outcome_{placement.outcome_status}",
                    what_would_change=(
                        f"Wait for {request.success_event} outcomes to settle{settle_msg} "
                        f"with positive confirmed volume."
                    ),
                    settles_on=settle,
                    source_ids=cand.source_ids,
                )
            )
        elif (
            constraint.spend_cap.remaining_capacity is not None
            and constraint.spend_cap.remaining_capacity <= 0
        ):
            triggers.append(
                DecisionChangeTrigger(
                    ad_id=cand.ad_id,
                    scope_id=cand.scope_id,
                    blocker="zero_remaining_capacity",
                    what_would_change=(
                        f"Reopen capacity or increase ad_limits for ({cand.ad_id}, {cand.scope_id})."
                    ),
                    source_ids=cand.source_ids,
                )
            )

    if unallocated_budget_usd > _EPS:
        for cand in ranked:
            if cand.allocated_usd > _EPS and cand.effective_cap_usd is not None:
                triggers.append(
                    DecisionChangeTrigger(
                        ad_id=cand.ad_id,
                        scope_id=cand.scope_id,
                        blocker="cap_reached",
                        what_would_change=(
                            f"Increase spend cap on ({cand.ad_id}, {cand.scope_id}) above "
                            f"${cand.effective_cap_usd:.2f} to absorb up to "
                            f"${unallocated_budget_usd:.2f} unallocated budget."
                        ),
                        source_ids=cand.source_ids,
                    )
                )

    return triggers


def optimize_budget(
    request: MarketingRequest,
    scopes: Optional[Sequence[CaseScope]] = None,
    deliveries: Optional[Sequence[DeliveryRecord]] = None,
    outcome_reports: Optional[Sequence[OutcomeReport]] = None,
    secondary_reports: Optional[Sequence[SecondaryReport]] = None,
    ad_limits: Optional[Sequence[AdLimit]] = None,
) -> BudgetOptimizationResult:
    """Run deterministic capped budget optimization for *request*."""
    resolved_scopes = (
        list(scopes) if scopes is not None else get_case_scopes(request.case_id)
    )
    scope_by_id = {s.scope_id: s for s in resolved_scopes}
    scope_ids = list(scope_by_id.keys())

    resolved_deliveries = (
        [
            d
            for d in deliveries
            if d.delivery_date <= request.as_of and d.scope_id in scope_by_id
        ]
        if deliveries is not None
        else (get_deliveries_by_scopes(scope_ids, request.as_of) if scope_ids else [])
    )
    delivery_ids = [d.delivery_id for d in resolved_deliveries]

    resolved_outcomes = (
        list(outcome_reports)
        if outcome_reports is not None
        else (get_outcomes_by_deliveries(delivery_ids, request.as_of) if delivery_ids else [])
    )
    resolved_secondary = (
        list(secondary_reports)
        if secondary_reports is not None
        else (get_secondary_by_deliveries(delivery_ids, request.as_of) if delivery_ids else [])
    )
    resolved_limits = (
        list(ad_limits)
        if ad_limits is not None
        else (get_ad_limits(scope_ids, request.as_of) if scope_ids else [])
    )

    placements = aggregate_placement_metrics(
        deliveries=resolved_deliveries,
        outcome_reports=resolved_outcomes,
        secondary_reports=resolved_secondary,
        success_event=request.success_event,
        secondary_metric=request.secondary_metric,
        as_of=request.as_of,
    )
    placement_map: dict[tuple[str, str], PlacementMetrics] = {
        (p.ad_id, p.scope_id): p for p in placements
    }

    constraints = evaluate_case_constraints(
        request=request,
        scopes=resolved_scopes,
        deliveries=resolved_deliveries,
        secondary_reports=resolved_secondary,
        ad_limits=resolved_limits,
    )
    constraint_map: dict[tuple[str, str], CandidateConstraintEvaluation] = {
        (c.ad_id, c.scope_id): c for c in constraints
    }

    all_candidates: list[CandidateEvaluation] = []
    eligible_with_keys: list[tuple[tuple[float, str, str], CandidateEvaluation]] = []
    rejected_candidates: list[CandidateEvaluation] = []

    for c in constraints:
        placement = placement_map.get((c.ad_id, c.scope_id))
        primary: Optional[PrimaryMetricReport] = None
        if placement is not None:
            primary = compute_primary_metric(
                placement=placement,
                request=request,
                ad_limits=resolved_limits,
                round_digits=None,
            )

        reasons = _collect_rejection_reasons(
            constraint=c,
            placement=placement,
            primary=primary,
            request=request,
        )

        combined_sources = _dedupe_preserve_order(
            [
                *c.source_ids,
                *(placement.delivery_ids if placement is not None else []),
                *(placement.outcome_report_ids if placement is not None else []),
            ]
        )

        is_eligible = len(reasons) == 0 and c.is_allocatable
        ranking_score: Optional[float] = None
        sort_key: Optional[tuple[float, str, str]] = None
        if is_eligible and placement is not None and primary is not None:
            ranking_score, sort_key = _compute_ranking_score(
                objective=request.objective,
                placement=placement,
                primary=primary,
            )

        cand = CandidateEvaluation(
            ad_id=c.ad_id,
            scope_id=c.scope_id,
            eligible=is_eligible,
            rejection_reasons=reasons,
            rejection_reason="; ".join(reasons) if reasons else None,
            ranking_score=ranking_score,
            primary_metric=primary,
            secondary_status=c.secondary.metric_status,
            secondary_constraint_status=c.secondary.status,
            spend_usd=placement.spend_usd if placement is not None else None,
            qualifying_outcomes=(
                placement.qualifying_outcomes if placement is not None else None
            ),
            scope_max_spend_usd=c.spend_cap.scope_max_spend_usd,
            ad_max_spend_usd=c.spend_cap.ad_max_spend_usd,
            effective_cap_usd=c.spend_cap.effective_max_spend_usd,
            remaining_capacity=c.spend_cap.remaining_capacity,
            allocated_usd=0.0,
            source_ids=combined_sources,
        )
        all_candidates.append(cand)
        if is_eligible and sort_key is not None:
            eligible_with_keys.append((sort_key, cand))
        else:
            rejected_candidates.append(cand)

    eligible_with_keys.sort(key=lambda pair: pair[0])
    ranked_candidates = [cand for _, cand in eligible_with_keys]

    remaining_budget = max(0.0, float(request.budget_usd))
    scope_remaining: dict[str, float] = {
        s.scope_id: (
            float(s.max_spend_usd) if s.max_spend_usd is not None else float("inf")
        )
        for s in resolved_scopes
    }

    allocations: list[AllocationItem] = []
    for cand in ranked_candidates:
        if remaining_budget <= _EPS:
            break
        ad_cap = (
            float(cand.ad_max_spend_usd)
            if cand.ad_max_spend_usd is not None
            else float("inf")
        )
        s_cap = scope_remaining.get(cand.scope_id, float("inf"))
        alloc = min(remaining_budget, ad_cap, s_cap)
        if alloc > _EPS:
            alloc_rounded = round(alloc, 2)
            allocations.append(
                AllocationItem(
                    ad_variant_id=cand.ad_id,
                    scope=ScopeRef(scope_id=cand.scope_id),
                    allocation_usd=alloc_rounded,
                )
            )
            cand.allocated_usd = alloc_rounded
            remaining_budget = max(0.0, remaining_budget - alloc_rounded)
            if math.isfinite(s_cap):
                scope_remaining[cand.scope_id] = max(0.0, s_cap - alloc_rounded)

    allocated_budget_usd = round(sum(a.allocation_usd for a in allocations), 2)
    unallocated_budget_usd = round(
        max(0.0, float(request.budget_usd) - allocated_budget_usd), 2
    )

    unallocated_reasons: list[UnallocatedReason] = []
    if unallocated_budget_usd > _EPS:
        if request.budget_usd <= _EPS:
            unallocated_reasons.append(
                UnallocatedReason(
                    code="zero_budget",
                    detail="Request budget_usd is 0.0; no funds available to allocate.",
                )
            )
        elif not ranked_candidates:
            unallocated_reasons.append(
                UnallocatedReason(
                    code="no_eligible_candidates",
                    detail=(
                        f"All {len(rejected_candidates)} candidate(s) failed eligibility, "
                        "constraint, or outcome confirmation checks; budget left unallocated."
                    ),
                )
            )
        else:
            unallocated_reasons.append(
                UnallocatedReason(
                    code="cap_constrained",
                    detail=(
                        f"Eligible candidates reached scope/ad spend caps after allocating "
                        f"${allocated_budget_usd:.2f}; ${unallocated_budget_usd:.2f} remains "
                        "unallocated without forcing spend into ineligible candidates."
                    ),
                )
            )

    what_would_change = _build_decision_change_triggers(
        rejected=rejected_candidates,
        ranked=ranked_candidates,
        constraint_map=constraint_map,
        placement_map=placement_map,
        request=request,
        unallocated_budget_usd=unallocated_budget_usd,
    )

    return BudgetOptimizationResult(
        case_id=request.case_id,
        objective=request.objective,
        budget_usd=round(float(request.budget_usd), 2),
        allocations=allocations,
        allocated_budget_usd=allocated_budget_usd,
        unallocated_budget_usd=unallocated_budget_usd,
        candidates=all_candidates,
        ranked_candidates=ranked_candidates,
        rejected_candidates=rejected_candidates,
        unallocated_reasons=unallocated_reasons,
        what_would_change_decision=what_would_change,
    )
