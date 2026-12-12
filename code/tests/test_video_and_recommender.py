"""Tests for code.creative.video_inspector and code.creative.creative_recommender."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from code.creative import video_inspector
from code.creative.creative_recommender import (
    CreativeRecommendationRecord,
    build_copy_recommendation,
    build_image_recommendation,
    build_video_segment_recommendation,
    collect_evidence_refs,
    to_creative_recommendations,
)
from code.creative.video_inspector import (
    EN_DASH,
    analyze_video_segments,
    format_segment_range,
    inspect_video,
    inspect_video_with_gemini,
    verify_video_asset,
)
from code.repositories.ad_repository import get_ad_by_id
from code.repositories.video_repository import get_video_segments_by_deliveries
from code.schemas import AdVariant, CreativeRecommendation, EvidenceRef, VideoSegmentMetric


def test_format_segment_range_en_dash_and_subsecond() -> None:
    assert format_segment_range(3000, 4000) == f"00:03{EN_DASH}00:04"
    assert format_segment_range(4000, 7800) == f"00:04{EN_DASH}00:07.8"
    assert format_segment_range(65000, 72500) == f"01:05{EN_DASH}01:12.5"


def test_verify_video_asset_real_and_missing() -> None:
    ad = get_ad_by_id("ad_13")
    if ad is not None and ad.media_path and ad.media_path.endswith(".mp4"):
        asset = verify_video_asset(ad.media_path, ad_id=ad.ad_id)
    else:
        ad_video = get_ad_by_id("ad_52")
        assert ad_video is not None and ad_video.media_path is not None
        asset = verify_video_asset(ad_video.media_path, ad_id=ad_video.ad_id)

    assert asset.exists is True
    assert asset.sha256 is not None and len(asset.sha256) == 64
    assert asset.file_size_bytes is not None and asset.file_size_bytes > 0

    missing = verify_video_asset("media/does-not-exist/clip.mp4", ad_id="ad_missing")
    assert missing.exists is False
    assert missing.sha256 is None
    assert missing.error is not None

    empty = verify_video_asset("", ad_id="ad_empty")
    assert empty.exists is False
    assert empty.error is not None


def test_analyze_video_segments_real_case_01_and_as_of_cutoff() -> None:
    segments = get_video_segments_by_deliveries(["delivery_03"], as_of="2026-06-01")
    assert len(segments) >= 2

    analysis = analyze_video_segments(segments, as_of="2026-06-01")
    assert analysis.proves_final_outcomes is False
    assert "do not prove final business outcomes" in analysis.engagement_caveat
    assert analysis.peak_cta_segment is not None
    assert analysis.peak_cta_segment.segment_report_id == "video-segment_02"
    assert analysis.peak_cta_segment.timestamp_range == f"00:03{EN_DASH}00:04"
    assert analysis.peak_cta_segment.retention_rate == pytest.approx(580 / 690)
    assert analysis.peak_cta_segment.cta_click_rate == pytest.approx(36 / 690)

    # Filtering by earlier as_of excludes segments reported after the cutoff
    early = analyze_video_segments(segments, as_of="2026-05-01")
    assert early.filtered_segments_count == 0
    assert early.peak_cta_segment is None


def test_analyze_video_segments_zero_starts_and_peak_dropoff() -> None:
    segs = [
        VideoSegmentMetric(
            segment_report_id="seg_1",
            delivery_id="del_1",
            segment_start_ms=0,
            segment_end_ms=3000,
            playbacks_at_start=100,
            playbacks_at_end=40,
            cta_clicks=2,
            reported_on=date(2026, 5, 10),
        ),
        VideoSegmentMetric(
            segment_report_id="seg_2",
            delivery_id="del_1",
            segment_start_ms=3000,
            segment_end_ms=7800,
            playbacks_at_start=40,
            playbacks_at_end=36,
            cta_clicks=8,
            reported_on=date(2026, 5, 10),
        ),
        VideoSegmentMetric(
            segment_report_id="seg_3",
            delivery_id="del_1",
            segment_start_ms=7800,
            segment_end_ms=10000,
            playbacks_at_start=0,
            playbacks_at_end=0,
            cta_clicks=0,
            reported_on=date(2026, 5, 10),
        ),
    ]
    analysis = analyze_video_segments(segs, as_of=date(2026, 5, 10))
    assert analysis.peak_cta_segment is not None
    assert analysis.peak_cta_segment.segment_report_id == "seg_2"
    assert analysis.peak_cta_segment.timestamp_range == f"00:03{EN_DASH}00:07.8"
    assert analysis.peak_drop_off_segment is not None
    assert analysis.peak_drop_off_segment.segment_report_id == "seg_1"
    assert analysis.peak_drop_off_segment.drop_off_rate == pytest.approx(0.6)
    zero_seg = [s for s in analysis.segments if s.segment_report_id == "seg_3"][0]
    assert zero_seg.retention_rate is None
    assert zero_seg.cta_click_rate is None


def test_gemini_hook_skip_unavailable_and_disk_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake-mp4-bytes")
    asset = verify_video_asset("sample.mp4", ad_id="ad_test", dataset_dir=tmp_path)
    assert asset.exists is True

    skipped = inspect_video_with_gemini(asset, visual_inspect=False)
    assert skipped.status == "skipped"

    unavailable = inspect_video_with_gemini(
        asset, visual_inspect=True, api_key="", cache_dir=tmp_path / "cache"
    )
    assert unavailable.status == "unavailable"

    calls: list[tuple[str, str]] = []

    def fake_gemini(video_path: Path, api_key: str, model: str, prompt: str) -> str:
        calls.append((model, prompt))
        return "00:03-00:04 shows app order-ahead screen."

    monkeypatch.setattr(video_inspector, "_call_gemini_video", fake_gemini)

    cache_dir = tmp_path / "cache"
    first = inspect_video_with_gemini(
        asset,
        visual_inspect=True,
        api_key="test-key",
        model="gemini-2.5-flash",
        prompt_version="v1",
        cache_dir=cache_dir,
    )
    assert first.status == "completed"
    assert first.cache_hit is False
    assert len(calls) == 1

    second = inspect_video_with_gemini(
        asset,
        visual_inspect=True,
        api_key="test-key",
        model="gemini-2.5-flash",
        prompt_version="v1",
        cache_dir=cache_dir,
    )
    assert second.status == "cached"
    assert second.cache_hit is True
    assert second.visual_summary == first.visual_summary
    assert len(calls) == 1  # No duplicate API call on cache hit

    # Different prompt_version misses cache
    third = inspect_video_with_gemini(
        asset,
        visual_inspect=True,
        api_key="test-key",
        model="gemini-2.5-flash",
        prompt_version="v2",
        cache_dir=cache_dir,
    )
    assert third.status == "completed"
    assert third.cache_hit is False
    assert len(calls) == 2


def test_creative_recommender_provenance_and_schema_projection(tmp_path: Path) -> None:
    video_file = tmp_path / "ad13.mp4"
    video_file.write_bytes(b"video-content")
    segments = get_video_segments_by_deliveries(["delivery_03"], as_of="2026-06-01")
    inspection = inspect_video(
        media_path="ad13.mp4",
        ad_id="ad_13",
        segments=segments,
        as_of="2026-06-01",
        visual_inspect=False,
        dataset_dir=tmp_path,
    )

    video_rec = build_video_segment_recommendation(
        inspection,
        proposed_change="Open with the phone shot and 'Order ahead in the app.'",
        expected_metric="cost_per_outcome",
        element="video opening",
    )
    assert video_rec.is_hypothesis is True
    assert video_rec.source_id == "video-segment_02"
    assert video_rec.reference == f"00:03{EN_DASH}00:04"
    assert any(ref.source_id == "video-segment_02" for ref in video_rec.evidence_refs)
    assert any(ref.source_id == "ad_13" for ref in video_rec.evidence_refs)

    ad = AdVariant(
        ad_id="ad_139",
        campaign_id="campaign_29",
        ad_copy="First line. Run the assigned steps and check the result in your practice organization.",
        cta="Sign Up",
        ad_source="campaign",
        brand="TestBrand",
    )
    copy_rec = build_copy_recommendation(
        ad,
        element="second sentence of the copy",
        copy_line="Run the assigned steps and check the result in your practice organization.",
        proposed_change="Name the exact release-notes check.",
        expected_metric="cost_per_outcome",
    )
    assert copy_rec.source_id == "ad_139"
    assert copy_rec.is_hypothesis is True

    img_rec = build_image_recommendation(
        ad_id="ad_102",
        media_path="media/chagee/oolong.png",
        element="cup count",
        current_state="One Da Hong Pao oolong cup.",
        proposed_change="Make a two-cup version of the oolong still.",
        expected_metric="cost_per_outcome",
        reference="The winning still shows one Da Hong Pao oolong cup.",
    )
    assert img_rec.source_id == "ad_102"

    projected = to_creative_recommendations([video_rec, copy_rec, img_rec])
    assert all(isinstance(item, CreativeRecommendation) for item in projected)
    assert projected[0].reference == f"00:03{EN_DASH}00:04"

    refs = collect_evidence_refs([video_rec, copy_rec, img_rec])
    assert len(refs) == 4

    with pytest.raises(ValueError):
        CreativeRecommendationRecord(
            ad_variant_id="ad_1",
            element="headline",
            current_state="Old",
            proposed_change="New",
            source_id="",
            expected_metric="cost_per_outcome",
            evidence_refs=[EvidenceRef(source_id="ad_1", detail="copy")],
        )
    with pytest.raises(ValueError):
        CreativeRecommendationRecord(
            ad_variant_id="ad_1",
            element="headline",
            current_state="Old",
            proposed_change="New",
            source_id="ad_1",
            expected_metric="cost_per_outcome",
            evidence_refs=[],
        )
