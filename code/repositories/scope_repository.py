"""Repository for reading case_scopes.sqlite (client and peer scopes)."""

from __future__ import annotations

from pathlib import Path

from code.config import ADS_DB, CASE_SCOPES_DB, DELIVERY_REPORT_DB
from code.repositories.base import build_in_placeholders, fetch_all
from code.schemas import CaseScope


def get_case_scopes(
    case_id: str,
    db_path: Path | None = None,
) -> list[CaseScope]:
    """Return all scopes belonging to *case_id*."""
    rows = fetch_all(
        db_path or CASE_SCOPES_DB,
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
    )
    return [CaseScope.model_validate(dict(row)) for row in rows]


def get_peer_scopes_for_campaign(
    campaign_id: str,
    case_scopes_db: Path | None = None,
    delivery_db: Path | None = None,
    ads_db: Path | None = None,
) -> list[CaseScope]:
    """Return peer benchmark scopes (case_id IS NULL) linked to *campaign_id*."""
    peer_ad_rows = fetch_all(
        ads_db or ADS_DB,
        "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
        (campaign_id,),
    )
    peer_ad_ids = [row["ad_id"] for row in peer_ad_rows]
    if not peer_ad_ids:
        return []

    ad_placeholders = build_in_placeholders(peer_ad_ids)
    delivery_rows = fetch_all(
        delivery_db or DELIVERY_REPORT_DB,
        f"SELECT DISTINCT scope_id FROM delivery_report WHERE ad_id IN ({ad_placeholders})",
        peer_ad_ids,
    )
    peer_scope_ids = [row["scope_id"] for row in delivery_rows]
    if not peer_scope_ids:
        return []

    scope_placeholders = build_in_placeholders(peer_scope_ids)
    scope_rows = fetch_all(
        case_scopes_db or CASE_SCOPES_DB,
        f"""
        SELECT * FROM case_scopes
        WHERE case_id IS NULL AND scope_id IN ({scope_placeholders})
        ORDER BY scope_id
        """,
        peer_scope_ids,
    )
    return [CaseScope.model_validate(dict(row)) for row in scope_rows]
