"""Repository for reading ads.sqlite."""

from __future__ import annotations

from pathlib import Path

from code.config import ADS_DB
from code.repositories.base import fetch_all, fetch_one
from code.schemas import AdVariant


def get_ads_for_campaign(
    campaign_id: str,
    db_path: Path | None = None,
) -> list[AdVariant]:
    """Return all ad variants (campaign and peer) for *campaign_id*."""
    rows = fetch_all(
        db_path or ADS_DB,
        "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
        (campaign_id,),
    )
    return [AdVariant.model_validate(dict(row)) for row in rows]


def get_ad_by_id(
    ad_id: str,
    db_path: Path | None = None,
) -> AdVariant | None:
    """Return a single ad variant by *ad_id*, or ``None`` if not found."""
    row = fetch_one(
        db_path or ADS_DB,
        "SELECT * FROM ads WHERE ad_id = ?",
        (ad_id,),
    )
    return AdVariant.model_validate(dict(row)) if row is not None else None
