"""Repository for reading delivery_report.sqlite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.config import DELIVERY_REPORT_DB
from code.repositories.base import build_in_placeholders, fetch_all, normalize_as_of
from code.schemas import DeliveryRecord


def get_deliveries_by_scopes(
    scope_ids: Sequence[str],
    as_of: str | date,
    db_path: Path | None = None,
) -> list[DeliveryRecord]:
    """Return deliveries for *scope_ids* with ``delivery_date <= as_of``."""
    unique_scopes = list(dict.fromkeys(scope_ids))
    if not unique_scopes:
        return []

    placeholders = build_in_placeholders(unique_scopes)
    cutoff = normalize_as_of(as_of)
    rows = fetch_all(
        db_path or DELIVERY_REPORT_DB,
        f"""
        SELECT * FROM delivery_report
        WHERE scope_id IN ({placeholders})
          AND delivery_date <= ?
        ORDER BY delivery_date, delivery_id
        """,
        [*unique_scopes, cutoff],
    )
    return [DeliveryRecord.model_validate(dict(row)) for row in rows]
