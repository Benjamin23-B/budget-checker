"""Validation utilities for marketing request CSVs and loaded request records."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from code.config import MARKETING_REQUESTS_CSV, SAMPLE_MARKETING_REQUESTS_CSV
from code.schemas import MarketingRequest

REQUIRED_REQUEST_COLUMNS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

VALID_OBJECTIVES: frozenset[str] = frozenset(
    {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
)
VALID_SECONDARY_OPERATORS: frozenset[str] = frozenset({"<=", ">="})

_NON_EMPTY_FIELDS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "success_event",
    "secondary_metric",
)


@dataclass
class ValidationResult:
    """Outcome of validating a marketing request CSV or record collection."""

    is_valid: bool
    row_count: int
    errors: list[str] = field(default_factory=list)


def _is_valid_iso_date(value: str) -> bool:
    try:
        date.fromisoformat(value.strip())
        return True
    except (ValueError, TypeError):
        return False


def _parse_finite_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    return parsed if math.isfinite(parsed) else None


def validate_requests_csv(
    path: Path,
    expected_rows: int | None = None,
) -> ValidationResult:
    """Validate a marketing requests CSV file against schema and business rules."""
    resolved = Path(path)
    if not resolved.is_file():
        return ValidationResult(
            is_valid=False,
            row_count=0,
            errors=[f"CSV file not found: {resolved}"],
        )

    errors: list[str] = []
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return ValidationResult(
                is_valid=False,
                row_count=0,
                errors=["CSV file is empty or missing a header row."],
            )

        missing_cols = [
            col for col in REQUIRED_REQUEST_COLUMNS if col not in reader.fieldnames
        ]
        if missing_cols:
            return ValidationResult(
                is_valid=False,
                row_count=0,
                errors=[f"Missing required columns: {', '.join(missing_cols)}"],
            )

        seen_case_ids: set[str] = set()
        row_count = 0

        for row_idx, row in enumerate(reader, start=1):
            row_count += 1
            for req_field in _NON_EMPTY_FIELDS:
                if not (row.get(req_field) or "").strip():
                    errors.append(f"Row {row_idx}: '{req_field}' must be non-empty.")

            case_id = (row.get("case_id") or "").strip()
            if case_id:
                if case_id in seen_case_ids:
                    errors.append(f"Row {row_idx}: duplicate case_id '{case_id}'.")
                seen_case_ids.add(case_id)

            for date_field in ("as_of", "decision_deadline"):
                raw_date = row.get(date_field) or ""
                if not _is_valid_iso_date(raw_date):
                    errors.append(
                        f"Row {row_idx}: invalid ISO date for '{date_field}': {raw_date!r}."
                    )

            budget = _parse_finite_float(row.get("budget_usd", ""))
            if budget is None or budget < 0:
                errors.append(
                    f"Row {row_idx}: 'budget_usd' must be a non-negative number, got {row.get('budget_usd')!r}."
                )

            objective = (row.get("objective") or "").strip()
            if objective not in VALID_OBJECTIVES:
                errors.append(
                    f"Row {row_idx}: invalid objective {objective!r}."
                )

            operator = (row.get("secondary_operator") or "").strip()
            if operator not in VALID_SECONDARY_OPERATORS:
                errors.append(
                    f"Row {row_idx}: invalid secondary_operator {operator!r}."
                )

            limit_pct = _parse_finite_float(row.get("secondary_limit_pct", ""))
            if limit_pct is None:
                errors.append(
                    f"Row {row_idx}: 'secondary_limit_pct' must be numeric, got {row.get('secondary_limit_pct')!r}."
                )

            for opt_field in ("outcome_value_usd", "incentive_cost_usd"):
                raw_opt = (row.get(opt_field) or "").strip()
                if raw_opt and _parse_finite_float(raw_opt) is None:
                    errors.append(
                        f"Row {row_idx}: '{opt_field}' must be numeric when present, got {raw_opt!r}."
                    )

    if expected_rows is not None and row_count != expected_rows:
        errors.append(
            f"Expected {expected_rows} rows, found {row_count}."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        row_count=row_count,
        errors=errors,
    )


def validate_marketing_requests(path: Path | None = None) -> ValidationResult:
    """Validate dataset/marketing_requests.csv (expects 500 rows)."""
    return validate_requests_csv(path or MARKETING_REQUESTS_CSV, expected_rows=500)


def validate_sample_marketing_requests(path: Path | None = None) -> ValidationResult:
    """Validate dataset/sample_marketing_requests.csv (expects 37 rows)."""
    return validate_requests_csv(path or SAMPLE_MARKETING_REQUESTS_CSV, expected_rows=37)


def validate_request_records(
    requests: list[MarketingRequest],
    expected_rows: int | None = None,
) -> ValidationResult:
    """Validate already-parsed MarketingRequest records."""
    errors: list[str] = []
    seen_case_ids: set[str] = set()

    for idx, req in enumerate(requests, start=1):
        if not req.case_id.strip():
            errors.append(f"Record {idx}: 'case_id' must be non-empty.")
        elif req.case_id in seen_case_ids:
            errors.append(f"Record {idx}: duplicate case_id '{req.case_id}'.")
        seen_case_ids.add(req.case_id)

        if not math.isfinite(req.budget_usd) or req.budget_usd < 0:
            errors.append(
                f"Record {idx} ({req.case_id}): 'budget_usd' must be non-negative, got {req.budget_usd}."
            )
        if req.objective not in VALID_OBJECTIVES:
            errors.append(
                f"Record {idx} ({req.case_id}): invalid objective {req.objective!r}."
            )
        if req.secondary_operator not in VALID_SECONDARY_OPERATORS:
            errors.append(
                f"Record {idx} ({req.case_id}): invalid secondary_operator {req.secondary_operator!r}."
            )

    if expected_rows is not None and len(requests) != expected_rows:
        errors.append(f"Expected {expected_rows} records, found {len(requests)}.")

    return ValidationResult(
        is_valid=len(errors) == 0,
        row_count=len(requests),
        errors=errors,
    )
