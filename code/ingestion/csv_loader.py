"""Typed UTF-8 loaders for request CSVs, sample outputs, and campaign briefs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from code.config import (
    CAMPAIGN_BRIEFS_DIR,
    MARKETING_REQUESTS_CSV,
    SAMPLE_MARKETING_REQUESTS_CSV,
    SAMPLE_OUTPUT_CSV,
)
from code.repositories.brief_repository import _CAMPAIGN_ID_RE, _parse_brief_markdown
from code.schemas import CampaignBrief, CaseOutput, MarketingRequest

_OPTIONAL_FLOAT_FIELDS = ("outcome_value_usd", "incentive_cost_usd")
_JSON_OUTPUT_FIELDS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def _normalize_request_row(raw_row: dict[str, str]) -> dict[str, Any]:
    """Normalize empty CSV strings in optional numeric fields to None."""
    row: dict[str, Any] = dict(raw_row)
    for field in _OPTIONAL_FLOAT_FIELDS:
        val = row.get(field)
        if val is None or val.strip() == "":
            row[field] = None
    return row


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of raw string dictionaries."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"CSV file not found: {resolved}")
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        return list(reader)


def load_requests_csv(path: Path) -> list[MarketingRequest]:
    """Load and validate a marketing requests CSV file into MarketingRequest models."""
    rows = _read_csv_rows(path)
    return [MarketingRequest.model_validate(_normalize_request_row(r)) for r in rows]


def load_marketing_requests(path: Path | None = None) -> list[MarketingRequest]:
    """Load the full 500-row marketing_requests.csv dataset."""
    return load_requests_csv(path or MARKETING_REQUESTS_CSV)


def load_sample_marketing_requests(path: Path | None = None) -> list[MarketingRequest]:
    """Load the 37-row sample_marketing_requests.csv dataset."""
    return load_requests_csv(path or SAMPLE_MARKETING_REQUESTS_CSV)


def load_sample_outputs(path: Path | None = None) -> list[CaseOutput]:
    """Load and validate sample_output.csv into CaseOutput models."""
    rows = _read_csv_rows(path or SAMPLE_OUTPUT_CSV)
    outputs: list[CaseOutput] = []
    for raw_row in rows:
        parsed: dict[str, Any] = dict(raw_row)
        for field in _JSON_OUTPUT_FIELDS:
            raw_json = parsed.get(field, "")
            parsed[field] = json.loads(raw_json) if raw_json and raw_json.strip() else []
        outputs.append(CaseOutput.model_validate(parsed))
    return outputs


def load_campaign_brief(path: Path) -> CampaignBrief:
    """Load and parse a single campaign brief markdown file."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Campaign brief file not found: {resolved}")
    content = resolved.read_text(encoding="utf-8")
    id_match = _CAMPAIGN_ID_RE.search(content)
    campaign_id = id_match.group(1) if id_match else resolved.stem
    return _parse_brief_markdown(content, campaign_id, resolved)


def load_campaign_briefs(briefs_dir: Path | None = None) -> dict[str, CampaignBrief]:
    """Load all campaign brief markdown files keyed by campaign_id."""
    directory = Path(briefs_dir or CAMPAIGN_BRIEFS_DIR)
    if not directory.is_dir():
        raise FileNotFoundError(f"Campaign briefs directory not found: {directory}")

    briefs: dict[str, CampaignBrief] = {}
    for md_path in sorted(directory.glob("*.md")):
        brief = load_campaign_brief(md_path)
        briefs[brief.campaign_id] = brief
    return briefs
