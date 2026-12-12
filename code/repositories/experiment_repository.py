"""Repository for reading ab_tests.sqlite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.config import AB_TESTS_DB
from code.repositories.base import build_in_placeholders, fetch_all, normalize_as_of
from code.schemas import ABTestRecord


def get_ab_tests_by_deliveries(
    delivery_ids: Sequence[str],
    as_of: str | date,
    db_path: Path | None = None,
) -> list[ABTestRecord]:
    """Return A/B test arm records for *delivery_ids* with ``reported_on <= as_of``."""
    unique_deliveries = list(dict.fromkeys(delivery_ids))
    if not unique_deliveries:
        return []

    placeholders = build_in_placeholders(unique_deliveries)
    cutoff = normalize_as_of(as_of)
    rows = fetch_all(
        db_path or AB_TESTS_DB,
        f"""
        SELECT * FROM ab_tests
        WHERE delivery_id IN ({placeholders})
          AND reported_on <= ?
        ORDER BY comparison_id, arm_id, delivery_id
        """,
        [*unique_deliveries, cutoff],
    )
    return [ABTestRecord.model_validate(dict(row)) for row in rows]
