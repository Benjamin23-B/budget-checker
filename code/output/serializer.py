"""Deterministic serialization of CaseOutput models to CSV-ready row dicts."""

from __future__ import annotations

import json
import math
from typing import Any, Sequence

from code.schemas import (
    AllocationItem,
    CaseOutput,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    EvidenceRef,
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

JSON_OUTPUT_COLUMNS: tuple[str, ...] = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

_OPTIONAL_COMPARISON_FEASIBILITY_FIELDS: tuple[str, ...] = (
    "estimated_cost_usd",
    "available_for_test_usd",
    "fits_budget",
    "fits_deadline",
)


def _clean_number(value: float | int) -> int | float:
    """Format finite numbers cleanly, preserving 0 and whole-number ints."""
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite numeric value is not allowed: {value!r}")
    if numeric == 0.0:
        return 0
    if abs(numeric - round(numeric)) < 1e-9:
        return int(round(numeric))
    return round(numeric, 6)


def to_compact_json(value: Any) -> str:
    """Encode a Python object as compact single-line UTF-8 JSON without NaN/Infinity."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _serialize_allocation_item(item: AllocationItem) -> dict[str, Any]:
    if not math.isfinite(item.allocation_usd) or item.allocation_usd < 0:
        raise ValueError(
            f"Invalid allocation_usd {item.allocation_usd!r} for {item.ad_variant_id}"
        )
    return {
        "ad_variant_id": item.ad_variant_id,
        "scope": {"scope_id": item.scope.scope_id},
        "allocation_usd": _clean_number(item.allocation_usd),
    }


def _serialize_decision_metric_item(item: DecisionMetricItem) -> dict[str, Any]:
    primary_val = None if item.primary.value is None else _clean_number(item.primary.value)
    secondary_val = (
        None if item.secondary.value is None else _clean_number(item.secondary.value)
    )
    return {
        "ad_variant_id": item.ad_variant_id,
        "scope": {"scope_id": item.scope.scope_id},
        "primary": {
            "name": item.primary.name,
            "value": primary_val,
            "unit": item.primary.unit,
            "status": item.primary.status,
        },
        "secondary": {
            "name": item.secondary.name,
            "value": secondary_val,
            "unit": item.secondary.unit,
            "status": item.secondary.status,
            "operator": item.secondary.operator,
            "limit": _clean_number(item.secondary.limit),
            "meets_limit": item.secondary.meets_limit,
        },
    }


def _serialize_creative_recommendation(item: CreativeRecommendation) -> dict[str, Any]:
    return {
        "ad_variant_id": item.ad_variant_id,
        "element": item.element,
        "proposed_change": item.proposed_change,
        "reference": item.reference,
    }


def serialize_comparison_item(item: ComparisonItem) -> dict[str, Any]:
    """Serialize a ``ComparisonItem`` omitting inapplicable optional fields."""
    payload: dict[str, Any] = {
        "status": item.status,
        "comparison_id": None if item.status == "proposed" else item.comparison_id,
        "arms": list(item.arms),
        "varied": list(item.varied),
        "held_fixed": list(item.held_fixed),
    }

    if item.status == "analyzed":
        if item.finding is not None:
            payload["finding"] = item.finding
        if item.decision_rule is not None:
            payload["decision_rule"] = item.decision_rule
    else:
        if item.decision_rule is not None:
            payload["decision_rule"] = item.decision_rule
        if item.finding is not None:
            payload["finding"] = item.finding

    for field_name in _OPTIONAL_COMPARISON_FEASIBILITY_FIELDS:
        val = getattr(item, field_name)
        if val is not None:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                payload[field_name] = _clean_number(val)
            else:
                payload[field_name] = val

    if item.model_extra:
        for extra_key, extra_val in item.model_extra.items():
            if extra_val is not None and extra_key not in payload:
                payload[extra_key] = extra_val

    return payload


def _serialize_evidence_ref(item: EvidenceRef) -> dict[str, str]:
    return {
        "source_id": item.source_id,
        "detail": item.detail,
    }


def serialize_case_output(case_output: CaseOutput) -> dict[str, Any]:
    """Serialize a ``CaseOutput`` into an exact 8-column CSV row dictionary."""
    if not case_output.case_id or not case_output.case_id.strip():
        raise ValueError("CaseOutput.case_id must be non-empty")

    if (
        not math.isfinite(case_output.unallocated_budget_usd)
        or case_output.unallocated_budget_usd < 0
    ):
        raise ValueError(
            f"Invalid unallocated_budget_usd {case_output.unallocated_budget_usd!r} "
            f"for case {case_output.case_id}"
        )

    allocations = [
        _serialize_allocation_item(item) for item in case_output.allocations_json
    ]
    decision_metrics = [
        _serialize_decision_metric_item(item)
        for item in case_output.decision_metrics_json
    ]
    creative_recs = [
        _serialize_creative_recommendation(item)
        for item in case_output.creative_recommendations_json
    ]
    comparisons = [
        serialize_comparison_item(item) for item in case_output.comparisons_json
    ]
    evidence_refs = [
        _serialize_evidence_ref(item) for item in case_output.evidence_refs_json
    ]

    clean_rationale = (
        case_output.rationale.replace("\r\n", "\n").replace("\r", "\n")
    )

    return {
        "case_id": case_output.case_id.strip(),
        "allocations_json": to_compact_json(allocations),
        "unallocated_budget_usd": _clean_number(case_output.unallocated_budget_usd),
        "decision_metrics_json": to_compact_json(decision_metrics),
        "creative_recommendations_json": to_compact_json(creative_recs),
        "comparisons_json": to_compact_json(comparisons),
        "evidence_refs_json": to_compact_json(evidence_refs),
        "rationale": clean_rationale,
    }


def serialize_case_outputs(
    case_outputs: Sequence[CaseOutput],
) -> list[dict[str, Any]]:
    """Serialize a sequence of ``CaseOutput`` models to CSV-ready row dicts."""
    return [serialize_case_output(item) for item in case_outputs]
