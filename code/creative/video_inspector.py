"""Video asset verification, segment engagement analysis, and conditional Gemini inspection."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from code.config import DATASET_DIR, GEMINI_API_KEY, GEMINI_MODEL, REPO_ROOT
from code.repositories.video_repository import get_video_segments_by_deliveries
from code.schemas import VideoSegmentMetric

DEFAULT_PROMPT_VERSION = "v1"
DEFAULT_VIDEO_CACHE_DIR = REPO_ROOT / ".cache" / "creative_video"
EN_DASH = "\u2013"

ENGAGEMENT_OUTCOME_CAVEAT = (
    "Segment retention and CTA click rates measure mid-funnel video engagement only "
    "and do not prove final business outcomes (such as confirmed purchases, installs, "
    "or net value)."
)

DEFAULT_VIDEO_INSPECT_PROMPT = (
    "Inspect this advertisement video and summarize key visual scenes with MM:SS "
    "timestamps, on-screen text/offers, product/app shots, and call-to-action cues. "
    "Describe only what is directly visible or audible."
)


def _normalize_date(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return date.fromisoformat(str(value))


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds as ``MM:SS`` or ``MM:SS.f`` when sub-second precision exists."""
    if ms < 0:
        raise ValueError(f"Timestamp must be non-negative, got {ms}")
    total_seconds, rem_ms = divmod(ms, 1000)
    minutes, seconds = divmod(total_seconds, 60)
    if rem_ms == 0:
        return f"{minutes:02d}:{seconds:02d}"
    frac = f"{rem_ms / 1000:.3f}".lstrip("0").rstrip("0").rstrip(".")
    return f"{minutes:02d}:{seconds:02d}{frac}"


def format_segment_range(
    segment_start_ms: int,
    segment_end_ms: int,
    separator: str = EN_DASH,
) -> str:
    """Format a video segment range as ``MM:SS–MM:SS`` (using en-dash by default)."""
    return f"{format_timestamp_ms(segment_start_ms)}{separator}{format_timestamp_ms(segment_end_ms)}"


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the hex SHA-256 digest of *file_path*."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class VideoAssetInfo(BaseModel):
    """Provenance and integrity metadata for a video asset."""

    ad_id: Optional[str] = None
    media_path: Optional[str] = None
    resolved_path: Optional[str] = None
    exists: bool = False
    sha256: Optional[str] = None
    file_size_bytes: Optional[int] = None
    error: Optional[str] = None


class SegmentEngagementMetrics(BaseModel):
    """Computed engagement metrics for a single ``VideoSegmentMetric`` row."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    timestamp_range: str
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    reported_on: date
    retention_rate: Optional[float] = None
    drop_off_count: int = 0
    drop_off_rate: Optional[float] = None
    cta_click_rate: Optional[float] = None


class VideoSegmentAnalysis(BaseModel):
    """Aggregated segment-level analysis with explicit outcome caveats."""

    as_of: Optional[date] = None
    total_segments_input: int = 0
    filtered_segments_count: int = 0
    segments: list[SegmentEngagementMetrics] = Field(default_factory=list)
    peak_cta_segment: Optional[SegmentEngagementMetrics] = None
    peak_drop_off_segment: Optional[SegmentEngagementMetrics] = None
    proves_final_outcomes: bool = False
    engagement_caveat: str = ENGAGEMENT_OUTCOME_CAVEAT


class VideoVisualInspection(BaseModel):
    """Result of conditional Gemini 2.5 Flash video inspection."""

    status: str  # "completed" | "cached" | "skipped" | "unavailable" | "error"
    model: str = GEMINI_MODEL
    prompt_version: str = DEFAULT_PROMPT_VERSION
    cache_hit: bool = False
    cache_key: Optional[str] = None
    visual_summary: Optional[str] = None
    error: Optional[str] = None


class VideoInspectionResult(BaseModel):
    """Combined video asset provenance, segment engagement, and optional visual inspection."""

    asset: VideoAssetInfo
    segment_analysis: VideoSegmentAnalysis
    visual_inspection: VideoVisualInspection


def verify_video_asset(
    media_path: Optional[str],
    ad_id: Optional[str] = None,
    dataset_dir: Optional[Path] = None,
) -> VideoAssetInfo:
    """Verify video file exists at ``DATASET_DIR / media_path``, computing SHA-256 and size."""
    if not media_path or not media_path.strip():
        return VideoAssetInfo(
            ad_id=ad_id,
            media_path=media_path,
            exists=False,
            error="Empty or missing media_path",
        )

    base_dir = dataset_dir or DATASET_DIR
    resolved = base_dir / media_path
    if not resolved.exists() or not resolved.is_file():
        return VideoAssetInfo(
            ad_id=ad_id,
            media_path=media_path,
            resolved_path=str(resolved),
            exists=False,
            error=f"Video file not found at {resolved}",
        )

    return VideoAssetInfo(
        ad_id=ad_id,
        media_path=media_path,
        resolved_path=str(resolved),
        exists=True,
        sha256=compute_file_sha256(resolved),
        file_size_bytes=resolved.stat().st_size,
    )


def analyze_video_segments(
    segments: Sequence[VideoSegmentMetric],
    as_of: Optional[str | date] = None,
) -> VideoSegmentAnalysis:
    """Compute segment retention, CTA click rate, and peak CTA/drop-off segments.

    Filters *segments* to ``reported_on <= as_of`` when *as_of* is provided, and
    always flags ``proves_final_outcomes=False`` because segment engagement does
    not prove final business outcomes.
    """
    cutoff = _normalize_date(as_of) if as_of is not None else None
    filtered = [
        seg for seg in segments if cutoff is None or seg.reported_on <= cutoff
    ]

    computed: list[SegmentEngagementMetrics] = []
    for seg in sorted(
        filtered,
        key=lambda s: (s.delivery_id, s.segment_start_ms, s.segment_report_id),
    ):
        starts = seg.playbacks_at_start
        ends = seg.playbacks_at_end
        if starts > 0:
            retention = ends / starts
            drop_off_count = max(0, starts - ends)
            drop_off_rate = drop_off_count / starts
            cta_rate = seg.cta_clicks / starts
        else:
            retention = None
            drop_off_count = 0
            drop_off_rate = None
            cta_rate = None

        computed.append(
            SegmentEngagementMetrics(
                segment_report_id=seg.segment_report_id,
                delivery_id=seg.delivery_id,
                segment_start_ms=seg.segment_start_ms,
                segment_end_ms=seg.segment_end_ms,
                timestamp_range=format_segment_range(
                    seg.segment_start_ms, seg.segment_end_ms
                ),
                playbacks_at_start=starts,
                playbacks_at_end=ends,
                cta_clicks=seg.cta_clicks,
                reported_on=seg.reported_on,
                retention_rate=retention,
                drop_off_count=drop_off_count,
                drop_off_rate=drop_off_rate,
                cta_click_rate=cta_rate,
            )
        )

    cta_candidates = [
        s for s in computed if s.cta_click_rate is not None and s.cta_clicks > 0
    ]
    peak_cta = (
        max(
            cta_candidates,
            key=lambda s: (s.cta_click_rate or 0.0, s.cta_clicks, -s.segment_start_ms),
        )
        if cta_candidates
        else None
    )

    drop_candidates = [
        s for s in computed if s.drop_off_rate is not None and s.drop_off_count > 0
    ]
    peak_drop = (
        max(
            drop_candidates,
            key=lambda s: (s.drop_off_rate or 0.0, s.drop_off_count, -s.segment_start_ms),
        )
        if drop_candidates
        else None
    )

    return VideoSegmentAnalysis(
        as_of=cutoff,
        total_segments_input=len(segments),
        filtered_segments_count=len(computed),
        segments=computed,
        peak_cta_segment=peak_cta,
        peak_drop_off_segment=peak_drop,
        proves_final_outcomes=False,
        engagement_caveat=ENGAGEMENT_OUTCOME_CAVEAT,
    )


def _build_cache_key(sha256: str, prompt_version: str, model: str) -> str:
    raw = f"{sha256}:{prompt_version}:{model}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_file_path(cache_dir: Path, sha256: str, prompt_version: str, model: str) -> Path:
    safe_model = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model)
    return cache_dir / f"{sha256[:16]}_{prompt_version}_{safe_model}.json"


def _call_gemini_video(
    video_path: Path,
    api_key: str,
    model: str,
    prompt: str,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    video_bytes = video_path.read_bytes()
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
            prompt,
        ],
    )
    return (response.text or "").strip()


def inspect_video_with_gemini(
    asset: VideoAssetInfo,
    visual_inspect: bool = False,
    api_key: Optional[str] = None,
    model: str = GEMINI_MODEL,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompt: str = DEFAULT_VIDEO_INSPECT_PROMPT,
    cache_dir: Optional[Path] = None,
) -> VideoVisualInspection:
    """Conditionally inspect a video using Gemini 2.5 Flash with disk caching.

    Caching is keyed by ``(sha256, prompt_version, model)``. Skips external API
    calls when ``visual_inspect`` is ``False`` or ``GEMINI_API_KEY`` is unset.
    """
    if not visual_inspect:
        return VideoVisualInspection(
            status="skipped",
            model=model,
            prompt_version=prompt_version,
        )

    if not asset.exists or not asset.resolved_path or not asset.sha256:
        return VideoVisualInspection(
            status="unavailable",
            model=model,
            prompt_version=prompt_version,
            error=asset.error or "Video asset is unavailable for visual inspection",
        )

    resolved_key = api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY)
    if not resolved_key:
        return VideoVisualInspection(
            status="unavailable",
            model=model,
            prompt_version=prompt_version,
            error="GEMINI_API_KEY is not set",
        )

    target_cache_dir = cache_dir or DEFAULT_VIDEO_CACHE_DIR
    cache_key = _build_cache_key(asset.sha256, prompt_version, model)
    cache_path = _cache_file_path(target_cache_dir, asset.sha256, prompt_version, model)

    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("sha256") == asset.sha256
                and payload.get("prompt_version") == prompt_version
                and payload.get("model") == model
            ):
                return VideoVisualInspection(
                    status="cached",
                    model=model,
                    prompt_version=prompt_version,
                    cache_hit=True,
                    cache_key=cache_key,
                    visual_summary=payload.get("visual_summary"),
                )
        except (OSError, json.JSONDecodeError):
            pass

    try:
        summary = _call_gemini_video(
            video_path=Path(asset.resolved_path),
            api_key=resolved_key,
            model=model,
            prompt=prompt,
        )
    except Exception as exc:  # pragma: no cover - network/SDK failure path
        return VideoVisualInspection(
            status="error",
            model=model,
            prompt_version=prompt_version,
            cache_key=cache_key,
            error=str(exc),
        )

    target_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "cache_key": cache_key,
                "sha256": asset.sha256,
                "prompt_version": prompt_version,
                "model": model,
                "media_path": asset.media_path,
                "visual_summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return VideoVisualInspection(
        status="completed",
        model=model,
        prompt_version=prompt_version,
        cache_hit=False,
        cache_key=cache_key,
        visual_summary=summary,
    )


def inspect_video(
    media_path: Optional[str],
    ad_id: Optional[str] = None,
    segments: Optional[Sequence[VideoSegmentMetric]] = None,
    delivery_ids: Optional[Sequence[str]] = None,
    as_of: Optional[str | date] = None,
    visual_inspect: bool = False,
    dataset_dir: Optional[Path] = None,
    video_db_path: Optional[Path] = None,
    api_key: Optional[str] = None,
    model: str = GEMINI_MODEL,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    cache_dir: Optional[Path] = None,
) -> VideoInspectionResult:
    """Run full video inspection: asset verification, segment analysis, and optional Gemini hook."""
    asset = verify_video_asset(
        media_path=media_path,
        ad_id=ad_id,
        dataset_dir=dataset_dir,
    )

    loaded_segments: Sequence[VideoSegmentMetric]
    if segments is not None:
        loaded_segments = segments
    elif delivery_ids and as_of is not None:
        loaded_segments = get_video_segments_by_deliveries(
            delivery_ids=delivery_ids,
            as_of=as_of,
            db_path=video_db_path,
        )
    else:
        loaded_segments = []

    segment_analysis = analyze_video_segments(loaded_segments, as_of=as_of)
    visual = inspect_video_with_gemini(
        asset=asset,
        visual_inspect=visual_inspect,
        api_key=api_key,
        model=model,
        prompt_version=prompt_version,
        cache_dir=cache_dir,
    )
    return VideoInspectionResult(
        asset=asset,
        segment_analysis=segment_analysis,
        visual_inspection=visual,
    )
