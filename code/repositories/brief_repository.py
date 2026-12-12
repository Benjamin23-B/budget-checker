"""Repository for reading campaign brief markdown files."""

from __future__ import annotations

import re
from pathlib import Path

from code.config import CAMPAIGN_BRIEFS_DIR
from code.schemas import CampaignBrief

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s+`?([A-Za-z0-9_-]+)`?")
_USD_AMOUNT_RE = re.compile(r"USD\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _extract_bullet_value(text: str, label: str) -> str | None:
    pattern = re.compile(rf"^\s*-\s*\*\*{re.escape(label)}\*\*\s+(.+)$", re.MULTILINE)
    match = pattern.search(text)
    return match.group(1).strip() if match else None


def _extract_section_body(text: str, heading: str) -> str | None:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*\n+(.*?)(?=^##\s+|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


def _extract_usd(text: str | None) -> float | None:
    if not text:
        return None
    match = _USD_AMOUNT_RE.search(text.replace(",", ""))
    return float(match.group(1)) if match else None


def _parse_brief_markdown(content: str, campaign_id: str, file_path: Path) -> CampaignBrief:
    title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else file_path.stem

    total_budget_text = _extract_bullet_value(content, "Total budget")
    testing_allowance_text = _extract_bullet_value(content, "Testing allowance")

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        file_path=str(file_path),
        summary=_extract_section_body(content, "What the campaign is about"),
        primary_metric=_extract_bullet_value(content, "Primary metric"),
        qualifying_outcome=_extract_bullet_value(content, "Qualifying outcome"),
        total_budget_usd=_extract_usd(total_budget_text),
        testing_allowance_usd=_extract_usd(testing_allowance_text),
        decision_deadline_note=_extract_bullet_value(content, "Decision deadline"),
        raw_markdown=content,
    )


def get_campaign_brief(
    campaign_id: str,
    briefs_dir: Path | None = None,
) -> CampaignBrief | None:
    """Load and parse the campaign brief markdown matching *campaign_id*."""
    directory = briefs_dir or CAMPAIGN_BRIEFS_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"Campaign briefs directory not found: {directory}")

    id_token_re = re.compile(rf"\b{re.escape(campaign_id)}\b")

    for md_path in sorted(directory.glob("*.md")):
        content = md_path.read_text(encoding="utf-8")
        id_match = _CAMPAIGN_ID_RE.search(content)
        if id_match and id_match.group(1) == campaign_id:
            return _parse_brief_markdown(content, campaign_id, md_path)
        if md_path.stem == campaign_id or id_token_re.search(content):
            return _parse_brief_markdown(content, campaign_id, md_path)

    return None
