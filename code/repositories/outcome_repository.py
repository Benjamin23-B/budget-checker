"""Repository for reading outcome_reports.sqlite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.config import OUTCOME_REPORTS_DB
from code.repositories.base import build_in_placeholders, fetch_all, normalize_as_of
from code.schemas import OutcomeReport


def get_outcomes_by_deliveries(
    delivery_ids: Sequence[str],
    as_of: str | date,
    db_path: Path | None = None,
) -> list[OutcomeReport]:
    """Return outcome reports for *delivery_ids* with ``reported_on <= as_of``.

    Preserves pending rows where ``count IS NULL`` (with ``settles_on``).
    """
    unique_deliveries = list(dict.fromkeys(delivery_ids))
    if not unique_deliveries:
        return []

    placeholders = build_in_placeholders(unique_deliveries)
    cutoff = normalize_as_of(as_of)
    rows = fetch_all(
        db_path or OUTCOME_REPORTS_DB,
        f"""
        SELECT * FROM outcome_reports
        WHERE delivery_id IN ({placeholders})
          AND reported_on <= ?
        ORDER BY reported_on, report_id
        """,
        [*unique_deliveries, cutoff],
    )
    return [OutcomeReport.model_validate(dict(row)) for row in rows]
