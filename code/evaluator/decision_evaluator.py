"""Independent decision evaluator: eligibility, secondary limits, caps, and experiment separation."""

from __future__ import annotations

from collections import defaultdict

from code.analytics.constraint_engine import (
    evaluate_scope_eligibility,
    evaluate_secondary_constraint,
    evaluate_spend_cap,
)
from code.analytics.metrics import aggregate_placement_metrics
from code.evaluator.evaluation_report import DimensionEvalResult, compute_status
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_limits,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import CaseOutput, MarketingRequest, SecondaryReport

_TOLERANCE = 1e-2


def evaluate_decision(
    request: MarketingRequest,
    output: CaseOutput,
) -> DimensionEvalResult:
    """Verify all funded placements are eligible, confirmed, pass limits, respect caps, and don't confuse proposed tests."""
    errors: list[str] = []
    warnings: list[str] = []

    scopes = get_case_scopes(request.case_id)
    scopes_by_id = {s.scope_id: s for s in scopes}
    scope_ids = [s.scope_id for s in scopes]

    deliveries = get_deliveries_by_scopes(scope_ids, request.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    outcomes = get_outcomes_by_deliveries(delivery_ids, request.as_of)
    secondary_reports = get_secondary_by_deliveries(delivery_ids, request.as_of)
    ad_limits = get_ad_limits(scope_ids, request.as_of)
    ab_tests = get_ab_tests_by_deliveries(delivery_ids, request.as_of)
    valid_ab_ids = {ab.comparison_id for ab in ab_tests}

    placements = aggregate_placement_metrics(
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondary_reports,
        success_event=request.success_event,
        secondary_metric=request.secondary_metric,
        as_of=request.as_of,
    )
    placement_map = {(p.ad_id, p.scope_id): p for p in placements}

    secondary_by_pair: dict[tuple[str, str], list[SecondaryReport]] = defaultdict(list)
    delivery_pair = {d.delivery_id: (d.ad_id, d.scope_id) for d in deliveries}
    for sr in secondary_reports:
        pair = delivery_pair.get(sr.delivery_id)
        if pair is not None:
            secondary_by_pair[pair].append(sr)

    dm_by_pair = {
        (dm.ad_variant_id, dm.scope.scope_id): dm for dm in output.decision_metrics_json
    }

    total_allocated = 0.0
    allocated_by_scope: dict[str, float] = defaultdict(float)
    seen_alloc_pairs: set[tuple[str, str]] = set()

    for idx, alloc in enumerate(output.allocations_json):
        ad_id = alloc.ad_variant_id
        scope_id = alloc.scope.scope_id
        amount = float(alloc.allocation_usd)

        if (ad_id, scope_id) in seen_alloc_pairs:
            errors.append(
                f"allocations_json[{idx}]: duplicate funded placement ({ad_id}, {scope_id})."
            )
        seen_alloc_pairs.add((ad_id, scope_id))

        if amount < 0:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): negative allocation {amount}."
            )
            continue

        total_allocated += amount
        allocated_by_scope[scope_id] += amount

        if amount == 0:
            warnings.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): zero-dollar allocation entry."
            )
            continue

        # 1. Scope eligibility
        scope = scopes_by_id.get(scope_id)
        if scope is None:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): scope not found for case {request.case_id!r}."
            )
            continue

        elig = evaluate_scope_eligibility(scope)
        if elig.status != "PASS":
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): funded placement is ineligible "
                f"(eligible={scope.eligible!r}, status={elig.status})."
            )

        # 2. Confirmed outcomes
        placement = placement_map.get((ad_id, scope_id))
        if placement is None:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): no pre-cutoff delivery evidence."
            )
        elif placement.outcome_status != "confirmed":
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): funded placement lacks confirmed outcomes "
                f"(outcome_status={placement.outcome_status!r})."
            )
        elif (placement.qualifying_outcomes or 0) <= 0:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): funded placement has "
                f"zero qualifying outcomes ({placement.qualifying_outcomes!r})."
            )

        # 3. Secondary limit check (never FAIL or UNKNOWN/None)
        sec_res = evaluate_secondary_constraint(
            reports=secondary_by_pair.get((ad_id, scope_id), []),
            metric=request.secondary_metric,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            as_of=request.as_of,
        )
        if sec_res.status != "PASS" or sec_res.meets_limit is not True:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): funded placement fails or has unknown "
                f"secondary constraint (status={sec_res.status}, meets_limit={sec_res.meets_limit!r})."
            )

        dm = dm_by_pair.get((ad_id, scope_id))
        if dm is not None:
            if dm.secondary.meets_limit is not True:
                errors.append(
                    f"allocations_json[{idx}] ({ad_id}, {scope_id}): decision_metrics_json reports "
                    f"secondary.meets_limit={dm.secondary.meets_limit!r} for funded placement."
                )

        # 4. Ad-level limits & remaining_capacity
        spend_cap = evaluate_spend_cap(scope, ad_id, ad_limits, request.as_of)
        if spend_cap.remaining_capacity is not None and spend_cap.remaining_capacity <= 0:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): funded placement has "
                f"remaining_capacity={spend_cap.remaining_capacity} <= 0 (limit {spend_cap.active_limit_id})."
            )
        if spend_cap.ad_max_spend_usd is not None and amount > spend_cap.ad_max_spend_usd + _TOLERANCE:
            errors.append(
                f"allocations_json[{idx}] ({ad_id}, {scope_id}): allocation ${amount:.2f} exceeds "
                f"ad_limit max_spend_usd ${spend_cap.ad_max_spend_usd:.2f} ({spend_cap.active_limit_id})."
            )

    # 5. Scope-level aggregate caps
    for scope_id, scope_total in allocated_by_scope.items():
        scope = scopes_by_id.get(scope_id)
        if scope is not None and scope.max_spend_usd is not None:
            if scope_total > scope.max_spend_usd + _TOLERANCE:
                errors.append(
                    f"Scope {scope_id}: total allocated ${scope_total:.2f} exceeds "
                    f"scope max_spend_usd ${scope.max_spend_usd:.2f}."
                )

    # 6. Total budget cap
    if total_allocated > request.budget_usd + _TOLERANCE:
        errors.append(
            f"Total allocated ${total_allocated:.2f} exceeds case budget ${request.budget_usd:.2f}."
        )

    # 7. Never confuse proposed tests with analyzed results
    for idx, comp in enumerate(output.comparisons_json):
        if comp.status == "proposed" and comp.comparison_id is not None:
            errors.append(
                f"comparisons_json[{idx}]: proposed test has non-null comparison_id {comp.comparison_id!r} "
                f"(proposed tests must not be confused with analyzed results)."
            )
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in valid_ab_ids:
                errors.append(
                    f"comparisons_json[{idx}]: analyzed comparison {comp.comparison_id!r} is not backed by "
                    f"pre-cutoff ab_tests."
                )

    return DimensionEvalResult(
        status=compute_status(errors, warnings),
        errors=errors,
        warnings=warnings,
    )
