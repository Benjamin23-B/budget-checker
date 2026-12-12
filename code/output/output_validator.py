"""Post-write validation for generated output CSV files."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError

from code.output.serializer import JSON_OUTPUT_COLUMNS, OUTPUT_COLUMNS
from code.schemas import CaseOutput, MarketingRequest


class OutputValidationResult(BaseModel):
    """Structured result from validating a written output CSV file."""

    is_valid: bool
    row_count: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {value!r} (NaN/Infinity) is forbidden")


def _parse_finite_float(raw: str) -> Optional[float]:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _check_finite_recursive(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        errors.append(f"{path}: non-finite float {obj!r} is forbidden.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_recursive(item, f"{path}[{idx}]", errors)


def validate_output_csv(
    csv_path: Path,
    *,
    expected_row_count: Optional[int] = None,
    expected_case_ids: Optional[Sequence[str]] = None,
    requests: Optional[Sequence[MarketingRequest]] = None,
    budgets_by_case: Optional[Mapping[str, float]] = None,
    budget_tolerance: float = 1e-2,
    allow_empty: bool = False,
) -> OutputValidationResult:
    """Read back a written output CSV and validate format, schema, and budgets."""
    resolved = Path(csv_path)
    if not resolved.is_file():
        return OutputValidationResult(
            is_valid=False,
            row_count=0,
            errors=[f"Output CSV file not found: {resolved}"],
        )

    errors: list[str] = []
    warnings: list[str] = []

    raw_bytes = resolved.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        errors.append("Output CSV must use plain UTF-8 without a UTF-8 BOM.")
    if b"\r\n" in raw_bytes or b"\r" in raw_bytes:
        errors.append("Output CSV must use LF (\\n) line endings without CR (\\r).")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return OutputValidationResult(
            is_valid=False,
            row_count=0,
            errors=[f"Output CSV is not valid UTF-8: {exc}"],
        )

    lines = text.splitlines()
    if not lines:
        return OutputValidationResult(
            is_valid=False,
            row_count=0,
            errors=["Output CSV is empty."],
        )

    budget_map: dict[str, float] = dict(budgets_by_case or {})
    req_case_ids: list[str] = []
    if requests is not None:
        for req in requests:
            req_case_ids.append(req.case_id)
            budget_map.setdefault(req.case_id, req.budget_usd)

    target_case_ids = (
        list(expected_case_ids)
        if expected_case_ids is not None
        else (req_case_ids if requests is not None else None)
    )
    if expected_row_count is None and target_case_ids is not None:
        expected_row_count = len(target_case_ids)

    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return OutputValidationResult(
                is_valid=False,
                row_count=0,
                errors=["Output CSV is missing a header row."],
            )

        if tuple(reader.fieldnames) != OUTPUT_COLUMNS:
            errors.append(
                f"Header mismatch: expected {list(OUTPUT_COLUMNS)}, got {list(reader.fieldnames)}"
            )
            return OutputValidationResult(
                is_valid=False,
                row_count=0,
                errors=errors,
            )

        seen_case_ids: set[str] = set()
        row_count = 0

        for row_idx, raw_row in enumerate(reader, start=1):
            row_count += 1
            if None in raw_row:
                errors.append(
                    f"Row {row_idx}: extra unmapped CSV columns detected: {raw_row[None]!r}"
                )

            case_id = (raw_row.get("case_id") or "").strip()
            if not case_id:
                errors.append(f"Row {row_idx}: case_id is empty.")
                continue

            if case_id in seen_case_ids:
                errors.append(f"Row {row_idx}: duplicate case_id '{case_id}'.")
            seen_case_ids.add(case_id)

            unallocated_raw = (raw_row.get("unallocated_budget_usd") or "").strip()
            unallocated = _parse_finite_float(unallocated_raw)
            if unallocated is None or unallocated < 0:
                errors.append(
                    f"Row {row_idx} ({case_id}): unallocated_budget_usd must be a finite number >= 0, got {unallocated_raw!r}."
                )

            parsed_json_cols: dict[str, list[Any]] = {}
            for col in JSON_OUTPUT_COLUMNS:
                raw_cell = raw_row.get(col)
                if raw_cell is None or not raw_cell.strip():
                    errors.append(
                        f"Row {row_idx} ({case_id}): {col} is empty (expected JSON array, e.g. '[]')."
                    )
                    continue
                if "\n" in raw_cell or "\r" in raw_cell:
                    errors.append(
                        f"Row {row_idx} ({case_id}): {col} must be single-line JSON."
                    )

                try:
                    parsed = json.loads(
                        raw_cell,
                        parse_constant=_reject_json_constant,
                    )
                except ValueError as exc:
                    errors.append(
                        f"Row {row_idx} ({case_id}): invalid JSON in {col}: {exc}"
                    )
                    continue

                if not isinstance(parsed, list):
                    errors.append(
                        f"Row {row_idx} ({case_id}): {col} must be a JSON array, got {type(parsed).__name__}."
                    )
                    continue

                for item_idx, item in enumerate(parsed):
                    if not isinstance(item, dict):
                        errors.append(
                            f"Row {row_idx} ({case_id}): {col}[{item_idx}] must be a JSON object."
                        )
                    _check_finite_recursive(item, f"{case_id}.{col}[{item_idx}]", errors)

                parsed_json_cols[col] = parsed

            # Validate allocations non-negativity and budget reconciliation
            total_allocated = 0.0
            allocations_list = parsed_json_cols.get("allocations_json", [])
            for alloc_idx, alloc in enumerate(allocations_list):
                if not isinstance(alloc, dict):
                    continue
                amt_raw = alloc.get("allocation_usd")
                if not isinstance(amt_raw, (int, float)) or isinstance(amt_raw, bool):
                    errors.append(
                        f"Row {row_idx} ({case_id}): allocations_json[{alloc_idx}].allocation_usd must be numeric."
                    )
                    continue
                if not math.isfinite(amt_raw) or amt_raw < 0:
                    errors.append(
                        f"Row {row_idx} ({case_id}): allocations_json[{alloc_idx}].allocation_usd must be >= 0, got {amt_raw!r}."
                    )
                    continue
                total_allocated += float(amt_raw)

            if unallocated is not None and case_id in budget_map:
                expected_budget = float(budget_map[case_id])
                if total_allocated > expected_budget + budget_tolerance:
                    errors.append(
                        f"Row {row_idx} ({case_id}): total allocated ({total_allocated:.2f}) exceeds budget ({expected_budget:.2f})."
                    )
                reconciled = total_allocated + unallocated
                if abs(reconciled - expected_budget) > budget_tolerance:
                    errors.append(
                        f"Row {row_idx} ({case_id}): budget reconciliation mismatch: "
                        f"allocated ({total_allocated:.2f}) + unallocated ({unallocated:.2f}) = {reconciled:.2f} != {expected_budget:.2f}."
                    )

            # Schema validation via CaseOutput if all JSON columns parsed
            if len(parsed_json_cols) == len(JSON_OUTPUT_COLUMNS) and unallocated is not None:
                try:
                    CaseOutput.model_validate(
                        {
                            "case_id": case_id,
                            "allocations_json": parsed_json_cols["allocations_json"],
                            "unallocated_budget_usd": unallocated,
                            "decision_metrics_json": parsed_json_cols["decision_metrics_json"],
                            "creative_recommendations_json": parsed_json_cols[
                                "creative_recommendations_json"
                            ],
                            "comparisons_json": parsed_json_cols["comparisons_json"],
                            "evidence_refs_json": parsed_json_cols["evidence_refs_json"],
                            "rationale": raw_row.get("rationale") or "",
                        }
                    )
                except ValidationError as exc:
                    errors.append(
                        f"Row {row_idx} ({case_id}): CaseOutput schema validation failed: {exc}"
                    )

        if not allow_empty and row_count == 0:
            errors.append("Output CSV contains 0 data rows.")

        if expected_row_count is not None and row_count != expected_row_count:
            errors.append(
                f"Row count mismatch: expected {expected_row_count}, got {row_count}."
            )

        if target_case_ids is not None:
            expected_set = set(target_case_ids)
            missing_ids = sorted(expected_set - seen_case_ids)
            extra_ids = sorted(seen_case_ids - expected_set)
            if missing_ids:
                errors.append(
                    f"Missing case_ids ({len(missing_ids)}): {', '.join(missing_ids[:10])}"
                )
            if extra_ids:
                errors.append(
                    f"Unexpected case_ids ({len(extra_ids)}): {', '.join(extra_ids[:10])}"
                )

    return OutputValidationResult(
        is_valid=len(errors) == 0,
        row_count=row_count,
        errors=errors,
        warnings=warnings,
    )
