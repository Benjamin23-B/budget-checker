"""Independent creative evaluator: ad_variant_ids, source_ids, and video segment timestamps."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from code.config import DATASET_DIR
from code.creative.video_inspector import format_segment_range
from code.evaluator.evaluation_report import DimensionEvalResult, compute_status
from code.repositories import (
    get_ads_for_campaign,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_peer_scopes_for_campaign,
    get_video_segments_by_deliveries,
)
from code.schemas import CaseOutput, MarketingRequest

_TIMESTAMP_RANGE_RE = re.compile(
    r"(\d{2}:\d{2}(?:\.\d+)?)\s*[-\u2013]\s*(\d{2}:\d{2}(?:\.\d+)?)"
)
_MEDIA_EXTS = {".mp4", ".mov", ".webm", ".png", ".jpg", ".jpeg", ".webp"}


def _parse_timestamp_to_ms(ts: str) -> Optional[int]:
    """Parse ``MM:SS`` or ``MM:SS.fff`` into milliseconds."""
    parts = ts.split(":")
    if len(parts) != 2:
        return None
    try:
        minutes = int(parts[0])
        seconds = float(parts[1])
    except ValueError:
        return None
    if minutes < 0 or seconds < 0 or seconds >= 60:
        return None
    return int(round((minutes * 60 + seconds) * 1000))


def evaluate_creative(
    request: MarketingRequest,
    output: CaseOutput,
    *,
    dataset_dir: Optional[Path] = None,
) -> DimensionEvalResult:
    """Verify creative_recommendations_json ad_variant_ids, source_ids, and video segment timestamps."""
    errors: list[str] = []
    warnings: list[str] = []

    base_dir = dataset_dir or DATASET_DIR
    ads = get_ads_for_campaign(request.campaign_id)
    ads_by_id = {a.ad_id: a for a in ads}
    media_paths = {a.media_path for a in ads if a.media_path}

    case_scopes = get_case_scopes(request.case_id)
    peer_scopes = get_peer_scopes_for_campaign(request.campaign_id)
    all_scope_ids = [s.scope_id for s in case_scopes] + [s.scope_id for s in peer_scopes]

    deliveries = get_deliveries_by_scopes(all_scope_ids, request.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    delivery_to_ad = {d.delivery_id: d.ad_id for d in deliveries}
    video_segments = get_video_segments_by_deliveries(delivery_ids, request.as_of)

    valid_segment_ids = {v.segment_report_id for v in video_segments}
    segment_ranges_all: set[tuple[int, int]] = set()
    segment_ranges_by_ad: dict[str, set[tuple[int, int]]] = {}
    formatted_ranges_all: set[str] = set()
    for v in video_segments:
        span = (v.segment_start_ms, v.segment_end_ms)
        segment_ranges_all.add(span)
        formatted_ranges_all.add(format_segment_range(v.segment_start_ms, v.segment_end_ms, separator="-"))
        formatted_ranges_all.add(format_segment_range(v.segment_start_ms, v.segment_end_ms))
        ad_id = delivery_to_ad.get(v.delivery_id)
        if ad_id:
            segment_ranges_by_ad.setdefault(ad_id, set()).add(span)

    valid_creative_source_ids: set[str] = (
        set(ads_by_id.keys()) | media_paths | set(delivery_ids) | valid_segment_ids
    )

    for idx, rec in enumerate(output.creative_recommendations_json):
        if not rec.element.strip():
            errors.append(f"creative_recommendations_json[{idx}]: element is empty.")
        if not rec.proposed_change.strip():
            errors.append(f"creative_recommendations_json[{idx}]: proposed_change is empty.")

        if rec.ad_variant_id is not None:
            if rec.ad_variant_id not in ads_by_id:
                errors.append(
                    f"creative_recommendations_json[{idx}]: ad_variant_id {rec.ad_variant_id!r} "
                    f"not found in campaign {request.campaign_id!r}."
                )

        if not rec.ad_variant_id and not (rec.reference and rec.reference.strip()):
            warnings.append(
                f"creative_recommendations_json[{idx}]: missing both ad_variant_id and reference."
            )

        if rec.reference and rec.reference.strip():
            ref = rec.reference.strip()
            ts_match = _TIMESTAMP_RANGE_RE.search(ref)
            if ts_match:
                start_ms = _parse_timestamp_to_ms(ts_match.group(1))
                end_ms = _parse_timestamp_to_ms(ts_match.group(2))
                if start_ms is None or end_ms is None or start_ms >= end_ms:
                    errors.append(
                        f"creative_recommendations_json[{idx}]: invalid video segment timestamp range {ref!r}."
                    )
                else:
                    target_ranges = (
                        segment_ranges_by_ad.get(rec.ad_variant_id, set())
                        if rec.ad_variant_id
                        else segment_ranges_all
                    )
                    if (start_ms, end_ms) not in target_ranges:
                        errors.append(
                            f"creative_recommendations_json[{idx}]: video segment timestamp {ref!r} "
                            f"does not match any pre-cutoff video_segment_metrics record"
                            + (f" for ad {rec.ad_variant_id!r}" if rec.ad_variant_id else "")
                            + "."
                        )
            elif Path(ref).suffix.lower() in _MEDIA_EXTS or ref.startswith("media/"):
                asset_path = base_dir / ref
                if ref not in media_paths and not asset_path.is_file():
                    errors.append(
                        f"creative_recommendations_json[{idx}]: media reference {ref!r} "
                        f"not found in campaign ads or dataset directory."
                    )
            elif ref.startswith(("video-segment_", "ad_", "delivery_")):
                token = ref.split()[0]
                if token not in valid_creative_source_ids:
                    errors.append(
                        f"creative_recommendations_json[{idx}]: reference source_id {ref!r} "
                        f"not found in pre-cutoff campaign creative evidence."
                    )

    return DimensionEvalResult(
        status=compute_status(errors, warnings),
        errors=errors,
        warnings=warnings,
    )
