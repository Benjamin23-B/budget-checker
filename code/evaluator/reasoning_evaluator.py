"""Independent reasoning evaluator: metrics, secondary limits, budget arithmetic, and A/B feasibility."""

from __future__ import annotations

import math
from typing import Optional

from code.analytics.comparison_engine import analyze_all_ab_tests
from code.analytics.constraint_engine import evaluate_secondary_constraint
from code.analytics.experiment_analyzer import (
    parse_test_deadline_from_question,
    parse_test_pricing_from_question,
)
from code.analytics.metrics import aggregate_placement_metrics
from code.analytics.objective_engine import compute_primary_metric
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

_BUDGET_TOLERANCE = 1e-2
_METRIC_TOLERANCE = 0.02


def evaluate_reasoning(
    request: MarketingRequest,
    output: CaseOutput,
) -> DimensionEvalResult:
    """Independently recompute primary & secondary metrics, limit checks, budget arithmetic, and A/B feasibility."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Budget arithmetic: unallocated == budget - sum(allocations)
    total_allocated = sum(float(a.allocation_usd) for a in output.allocations_json)
    expected_unallocated = float(request.budget_usd) - total_allocated
    if not math.isfinite(output.unallocated_budget_usd) or output.unallocated_budget_usd < -1e-6:
        errors.append(
            f"unallocated_budget_usd must be finite and >= 0, got {output.unallocated_budget_usd!r}."
        )
    if abs(output.unallocated_budget_usd - expected_unallocated) > _BUDGET_TOLERANCE:
        errors.append(
            f"Budget arithmetic mismatch: unallocated ({output.unallocated_budget_usd:.2f}) != "
            f"budget ({request.budget_usd:.2f}) - allocated ({total_allocated:.2f}) = {expected_unallocated:.2f}."
        )

    # 2. Independently query repositories as_of cutoff
    scopes = get_case_scopes(request.case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_by_scopes(scope_ids, request.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    outcomes = get_outcomes_by_deliveries(delivery_ids, request.as_of)
    secondary_reports = get_secondary_by_deliveries(delivery_ids, request.as_of)
    ad_limits = get_ad_limits(scope_ids, request.as_of)
    ab_tests = get_ab_tests_by_deliveries(delivery_ids, request.as_of)

    placements = aggregate_placement_metrics(
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondary_reports,
        success_event=request.success_event,
        secondary_metric=request.secondary_metric,
        as_of=request.as_of,
    )
    placement_map = {(p.ad_id, p.scope_id): p for p in placements}

    secondary_by_pair: dict[tuple[str, str], list[SecondaryReport]] = {}
    delivery_pair = {d.delivery_id: (d.ad_id, d.scope_id) for d in deliveries}
    for sr in secondary_reports:
        pair = delivery_pair.get(sr.delivery_id)
        if pair is not None:
            secondary_by_pair.setdefault(pair, []).append(sr)

    # 3. Verify decision_metrics_json primary & secondary metrics and limit checks
    seen_pairs: set[tuple[str, str]] = set()
    for idx, dm in enumerate(output.decision_metrics_json):
        pair = (dm.ad_variant_id, dm.scope.scope_id)
        if pair in seen_pairs:
            warnings.append(
                f"decision_metrics_json[{idx}]: duplicate placement ({dm.ad_variant_id}, {dm.scope.scope_id})."
            )
        seen_pairs.add(pair)

        placement = placement_map.get(pair)
        if placement is None:
            if dm.primary.status != "unavailable" or dm.primary.value is not None:
                errors.append(
                    f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                    f"no pre-cutoff deliveries found, expected unavailable/None."
                )
            continue

        expected_primary = compute_primary_metric(placement, request, ad_limits)
        if dm.primary.name != expected_primary.name:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"primary.name {dm.primary.name!r} != expected {expected_primary.name!r}."
            )
        if dm.primary.status != expected_primary.status:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"primary.status {dm.primary.status!r} != expected {expected_primary.status!r}."
            )
        if (dm.primary.value is None) != (expected_primary.value is None):
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"primary.value nullability mismatch ({dm.primary.value!r} vs {expected_primary.value!r})."
            )
        elif dm.primary.value is not None and expected_primary.value is not None:
            if abs(dm.primary.value - expected_primary.value) > _METRIC_TOLERANCE:
                errors.append(
                    f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                    f"primary.value {dm.primary.value} != recomputed {expected_primary.value}."
                )

        pair_sec_reports = secondary_by_pair.get(pair, [])
        expected_sec_res = evaluate_secondary_constraint(
            reports=pair_sec_reports,
            metric=request.secondary_metric,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            as_of=request.as_of,
        )
        expected_sec = expected_sec_res.to_secondary_metric_report()

        if dm.secondary.name != expected_sec.name:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.name {dm.secondary.name!r} != expected {expected_sec.name!r}."
            )
        if dm.secondary.operator != expected_sec.operator:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.operator {dm.secondary.operator!r} != expected {expected_sec.operator!r}."
            )
        if abs(dm.secondary.limit - expected_sec.limit) > 1e-6:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.limit {dm.secondary.limit} != expected {expected_sec.limit}."
            )
        if dm.secondary.status != expected_sec.status:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.status {dm.secondary.status!r} != expected {expected_sec.status!r}."
            )
        if (dm.secondary.value is None) != (expected_sec.value is None):
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.value nullability mismatch ({dm.secondary.value!r} vs {expected_sec.value!r})."
            )
        elif dm.secondary.value is not None and expected_sec.value is not None:
            if abs(dm.secondary.value - expected_sec.value) > _METRIC_TOLERANCE:
                errors.append(
                    f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                    f"secondary.value {dm.secondary.value} != recomputed {expected_sec.value}."
                )
        if dm.secondary.meets_limit != expected_sec.meets_limit:
            errors.append(
                f"decision_metrics_json[{idx}] ({pair[0]}, {pair[1]}): "
                f"secondary.meets_limit {dm.secondary.meets_limit!r} != expected {expected_sec.meets_limit!r}."
            )

    # 4. Verify A/B test & proposed-test feasibility checks
    analyzed_tests = analyze_all_ab_tests(
        ab_records=ab_tests,
        deliveries=deliveries,
        outcome_reports=outcomes,
        secondary_reports=secondary_reports,
        request=request,
        ad_limits=ad_limits,
    )
    analyzed_by_id = {t.comparison_id: t for t in analyzed_tests}

    parsed_pricing = parse_test_pricing_from_question(request.question)
    parsed_deadline = parse_test_deadline_from_question(request.question, request.as_of)

    for idx, comp in enumerate(output.comparisons_json):
        if comp.status == "analyzed":
            if not comp.comparison_id:
                errors.append(f"comparisons_json[{idx}]: analyzed comparison missing comparison_id.")
                continue
            expected_comp = analyzed_by_id.get(comp.comparison_id)
            if expected_comp is None:
                errors.append(
                    f"comparisons_json[{idx}]: analyzed comparison_id {comp.comparison_id!r} "
                    f"not found in pre-cutoff ab_tests."
                )
                continue
            if expected_comp.status != "analyzed" or not expected_comp.comparability.is_comparable:
                errors.append(
                    f"comparisons_json[{idx}] ({comp.comparison_id}): comparison is "
                    f"incomparable or incomplete (status={expected_comp.status!r}, "
                    f"is_comparable={expected_comp.comparability.is_comparable})."
                )
            expected_arms = [arm.arm_id for arm in expected_comp.compared_entities]
            if sorted(comp.arms) != sorted(expected_arms):
                errors.append(
                    f"comparisons_json[{idx}] ({comp.comparison_id}): "
                    f"arms {comp.arms} != expected {expected_arms}."
                )
            if sorted(comp.varied) != sorted(expected_comp.varied):
                errors.append(
                    f"comparisons_json[{idx}] ({comp.comparison_id}): "
                    f"varied {comp.varied} != expected {expected_comp.varied}."
                )
        elif comp.status == "proposed":
            if comp.comparison_id is not None:
                errors.append(
                    f"comparisons_json[{idx}]: proposed test must have comparison_id=None, "
                    f"got {comp.comparison_id!r}."
                )
            if (
                comp.estimated_cost_usd is not None
                and comp.available_for_test_usd is not None
                and comp.fits_budget is not None
            ):
                expected_fits_budget = (
                    comp.estimated_cost_usd <= comp.available_for_test_usd + 1e-6
                )
                if comp.fits_budget != expected_fits_budget:
                    errors.append(
                        f"comparisons_json[{idx}]: fits_budget={comp.fits_budget} inconsistent with "
                        f"estimated_cost_usd={comp.estimated_cost_usd} vs "
                        f"available_for_test_usd={comp.available_for_test_usd}."
                    )
            if parsed_pricing is not None and comp.estimated_cost_usd is not None:
                expected_cost = parsed_pricing.total_estimated_cost_usd
                if expected_cost is not None and abs(comp.estimated_cost_usd - expected_cost) > _BUDGET_TOLERANCE:
                    warnings.append(
                        f"comparisons_json[{idx}]: estimated_cost_usd={comp.estimated_cost_usd} "
                        f"differs from question-parsed cost {expected_cost}."
                    )
            if parsed_deadline is not None and comp.fits_deadline is None:
                warnings.append(
                    f"comparisons_json[{idx}]: question specifies a test deadline but fits_deadline is None."
                )

    return DimensionEvalResult(
        status=compute_status(errors, warnings),
        errors=errors,
        warnings=warnings,
    )
