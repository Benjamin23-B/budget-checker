"""Repository for reading video_segment_metrics.sqlite."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

from code.config import VIDEO_SEGMENT_METRICS_DB
from code.repositories.base import build_in_placeholders, fetch_all, normalize_as_of
from code.schemas import VideoSegmentMetric


def get_video_segments_by_deliveries(
    delivery_ids: Sequence[str],
    as_of: str | date,
    db_path: Path | None = None,
) -> list[VideoSegmentMetric]:
    """Return video segment metrics for *delivery_ids* with ``reported_on <= as_of``."""
    unique_deliveries = list(dict.fromkeys(delivery_ids))
    if not unique_deliveries:
        return []

    placeholders = build_in_placeholders(unique_deliveries)
    cutoff = normalize_as_of(as_of)
    rows = fetch_all(
        db_path or VIDEO_SEGMENT_METRICS_DB,
        f"""
        SELECT * FROM video_segment_metrics
        WHERE delivery_id IN ({placeholders})
          AND reported_on <= ?
        ORDER BY delivery_id, segment_start_ms, segment_report_id
        """,
        [*unique_deliveries, cutoff],
    )
    return [VideoSegmentMetric.model_validate(dict(row)) for row in rows]
