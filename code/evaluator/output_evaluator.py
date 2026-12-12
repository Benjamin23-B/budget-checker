"""Independent output evaluator: wraps/extends CSV and JSON schema checks per case and batch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from code.evaluator.evaluation_report import DimensionEvalResult, EvalStatus, compute_status
from code.output.output_validator import OutputValidationResult, validate_output_csv
from code.output.serializer import JSON_OUTPUT_COLUMNS, serialize_case_output
from code.schemas import CaseOutput, MarketingRequest


class BatchOutputEvalResult(BaseModel):
    """Batch-level CSV and JSON schema evaluation result."""

    status: EvalStatus
    row_count: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    csv_validation: OutputValidationResult


def evaluate_batch_output(
    csv_path: Path,
    *,
    requests: Optional[Sequence[MarketingRequest]] = None,
    expected_row_count: Optional[int] = None,
    expected_case_ids: Optional[Sequence[str]] = None,
) -> BatchOutputEvalResult:
    """Validate an output CSV file at the batch level using ``validate_output_csv``."""
    val_result = validate_output_csv(
        csv_path,
        expected_row_count=expected_row_count,
        expected_case_ids=expected_case_ids,
        requests=requests,
    )
    status = compute_status(val_result.errors, val_result.warnings)
    return BatchOutputEvalResult(
        status=status,
        row_count=val_result.row_count,
        errors=list(val_result.errors),
        warnings=list(val_result.warnings),
        csv_validation=val_result,
    )


def evaluate_case_output(
    output: CaseOutput,
    request: Optional[MarketingRequest] = None,
) -> DimensionEvalResult:
    """Evaluate per-case CaseOutput schema, serializability, finite numbers, and rationale."""
    errors: list[str] = []
    warnings: list[str] = []

    if not output.case_id.strip():
        errors.append("case_id is empty.")

    if request is not None and output.case_id != request.case_id:
        errors.append(
            f"case_id mismatch: output {output.case_id!r} != request {request.case_id!r}."
        )

    if not math.isfinite(output.unallocated_budget_usd) or output.unallocated_budget_usd < 0:
        errors.append(
            f"unallocated_budget_usd must be finite and >= 0, got {output.unallocated_budget_usd!r}."
        )

    for idx, alloc in enumerate(output.allocations_json):
        if not math.isfinite(alloc.allocation_usd) or alloc.allocation_usd < 0:
            errors.append(
                f"allocations_json[{idx}].allocation_usd must be finite and >= 0, got {alloc.allocation_usd!r}."
            )

    if not output.rationale.strip():
        errors.append("rationale is empty.")
    elif "\n" in output.rationale or "\r" in output.rationale:
        warnings.append("rationale contains newline characters.")

    try:
        serialized = serialize_case_output(output)
        for col in JSON_OUTPUT_COLUMNS:
            val = serialized.get(col, "")
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Serialized {col} is empty.")
            elif "\n" in val or "\r" in val:
                errors.append(f"Serialized {col} is not single-line JSON.")
    except Exception as exc:
        errors.append(f"Serialization failed: {exc}")

    return DimensionEvalResult(
        status=compute_status(errors, warnings),
        errors=errors,
        warnings=warnings,
    )
