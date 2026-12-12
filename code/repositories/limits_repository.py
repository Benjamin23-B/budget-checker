"""Repository for reading ad_limits.sqlite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.config import AD_LIMITS_DB
from code.repositories.base import build_in_placeholders, fetch_all, normalize_as_of
from code.schemas import AdLimit


def get_ad_limits(
    scope_ids: Sequence[str],
    as_of: str | date,
    db_path: Path | None = None,
) -> list[AdLimit]:
    """Return ad limits for *scope_ids* where ``reported_on <= as_of`` and ``effective_on <= as_of``."""
    unique_scopes = list(dict.fromkeys(scope_ids))
    if not unique_scopes:
        return []

    placeholders = build_in_placeholders(unique_scopes)
    cutoff = normalize_as_of(as_of)
    rows = fetch_all(
        db_path or AD_LIMITS_DB,
        f"""
        SELECT * FROM ad_limits
        WHERE scope_id IN ({placeholders})
          AND reported_on <= ?
          AND effective_on <= ?
        ORDER BY effective_on, reported_on, limit_id
        """,
        [*unique_scopes, cutoff, cutoff],
    )
    return [AdLimit.model_validate(dict(row)) for row in rows]
