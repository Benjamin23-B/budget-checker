"""Structured creative recommendation builder with strict provenance and hypothesis tracking."""

from __future__ import annotations

from typing import Optional, Sequence

from pydantic import BaseModel, Field, model_validator

from code.creative.video_inspector import (
    SegmentEngagementMetrics,
    VideoInspectionResult,
)
from code.schemas import AdVariant, CreativeRecommendation, EvidenceRef


class CreativeRecommendationRecord(BaseModel):
    """Rich internal creative recommendation record with full provenance."""

    ad_variant_id: Optional[str] = None
    element: str
    current_state: str
    proposed_change: str
    reference: Optional[str] = None
    source_id: str
    expected_metric: str
    is_hypothesis: bool = True
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    reason: Optional[str] = None

    @model_validator(mode="after")
    def _validate_provenance(self) -> "CreativeRecommendationRecord":
        if not self.source_id.strip():
            raise ValueError("source_id must be non-empty for recommendation traceability")
        if not self.evidence_refs:
            raise ValueError("evidence_refs must contain at least one EvidenceRef")
        if not (
            (self.reference and self.reference.strip())
            or (self.ad_variant_id and self.ad_variant_id.strip())
            or self.source_id.strip()
        ):
            raise ValueError(
                "Recommendation must trace to an exact asset path, copy line, or source record ID"
            )
        return self

    def to_creative_recommendation(self) -> CreativeRecommendation:
        """Convert to the output schema ``CreativeRecommendation``."""
        return CreativeRecommendation(
            ad_variant_id=self.ad_variant_id,
            element=self.element,
            proposed_change=self.proposed_change,
            reference=self.reference,
        )


def build_recommendation(
    *,
    ad_variant_id: Optional[str],
    element: str,
    current_state: str,
    proposed_change: str,
    reference: Optional[str],
    source_id: str,
    expected_metric: str,
    evidence_refs: Sequence[EvidenceRef],
    is_hypothesis: bool = True,
    reason: Optional[str] = None,
) -> CreativeRecommendationRecord:
    """Construct and validate a ``CreativeRecommendationRecord``."""
    return CreativeRecommendationRecord(
        ad_variant_id=ad_variant_id,
        element=element,
        current_state=current_state,
        proposed_change=proposed_change,
        reference=reference,
        source_id=source_id,
        expected_metric=expected_metric,
        is_hypothesis=is_hypothesis,
        evidence_refs=list(evidence_refs),
        reason=reason,
    )


def build_video_segment_recommendation(
    inspection: VideoInspectionResult,
    *,
    proposed_change: str,
    expected_metric: str,
    element: str = "video opening",
    segment: Optional[SegmentEngagementMetrics] = None,
    current_state: Optional[str] = None,
    reason: Optional[str] = None,
) -> CreativeRecommendationRecord:
    """Build a hypothesis recommendation grounded in a ``VideoSegmentMetric`` record.

    Defaults to ``inspection.segment_analysis.peak_cta_segment`` (or
    ``peak_drop_off_segment`` if no CTA clicks exist). Always traces to
    ``segment_report_id``, formatted timestamp range, and ``media_path``/``ad_id``.
    """
    target_segment = (
        segment
        or inspection.segment_analysis.peak_cta_segment
        or inspection.segment_analysis.peak_drop_off_segment
    )
    if target_segment is None:
        raise ValueError(
            "Cannot build video segment recommendation without a segment metric"
        )

    ad_id = inspection.asset.ad_id
    media_path = inspection.asset.media_path
    cta_pct = (
        f"{target_segment.cta_click_rate * 100:.2f}%"
        if target_segment.cta_click_rate is not None
        else "unavailable"
    )
    retention_pct = (
        f"{target_segment.retention_rate * 100:.1f}%"
        if target_segment.retention_rate is not None
        else "unavailable"
    )

    resolved_current_state = current_state or (
        f"Segment {target_segment.timestamp_range} in {media_path or ad_id or 'video'} "
        f"recorded {target_segment.cta_clicks} CTA clicks across "
        f"{target_segment.playbacks_at_start} starts ({cta_pct} CTA click rate, "
        f"{retention_pct} retention)."
    )

    refs = [
        EvidenceRef(
            source_id=target_segment.segment_report_id,
            detail=(
                f"Segment {target_segment.timestamp_range} "
                f"(delivery {target_segment.delivery_id}): "
                f"{target_segment.cta_clicks} CTA clicks / "
                f"{target_segment.playbacks_at_start} starts ({cta_pct}), "
                f"{target_segment.playbacks_at_end} ends ({retention_pct} retention). "
                f"Mid-funnel engagement only; does not prove final outcomes."
            ),
        )
    ]
    if ad_id and media_path:
        refs.append(
            EvidenceRef(
                source_id=ad_id,
                detail=f"Video asset path: {media_path}"
                + (f" (sha256={inspection.asset.sha256[:12]})" if inspection.asset.sha256 else ""),
            )
        )

    return CreativeRecommendationRecord(
        ad_variant_id=ad_id,
        element=element,
        current_state=resolved_current_state,
        proposed_change=proposed_change,
        reference=target_segment.timestamp_range,
        source_id=target_segment.segment_report_id,
        expected_metric=expected_metric,
        is_hypothesis=True,
        evidence_refs=refs,
        reason=reason,
    )


def build_copy_recommendation(
    ad: AdVariant,
    *,
    element: str,
    copy_line: str,
    proposed_change: str,
    expected_metric: str,
    reason: Optional[str] = None,
    extra_evidence_refs: Sequence[EvidenceRef] = (),
) -> CreativeRecommendationRecord:
    """Build a copy recommendation tracing to ``ad.ad_id`` and an exact copy line."""
    if not copy_line.strip():
        raise ValueError("copy_line must be non-empty for copy recommendation traceability")

    refs = [
        EvidenceRef(
            source_id=ad.ad_id,
            detail=f"Exact copy line in {ad.ad_id} ({element}): \"{copy_line}\"",
        ),
        *extra_evidence_refs,
    ]
    return CreativeRecommendationRecord(
        ad_variant_id=ad.ad_id,
        element=element,
        current_state=copy_line,
        proposed_change=proposed_change,
        reference=copy_line,
        source_id=ad.ad_id,
        expected_metric=expected_metric,
        is_hypothesis=True,
        evidence_refs=refs,
        reason=reason,
    )


def build_image_recommendation(
    *,
    ad_id: Optional[str],
    media_path: str,
    element: str,
    current_state: str,
    proposed_change: str,
    expected_metric: str,
    reference: Optional[str] = None,
    sha256: Optional[str] = None,
    reason: Optional[str] = None,
    extra_evidence_refs: Sequence[EvidenceRef] = (),
) -> CreativeRecommendationRecord:
    """Build an image recommendation tracing to ``ad_id`` and exact ``media_path``."""
    if not media_path.strip():
        raise ValueError("media_path must be non-empty for image recommendation traceability")

    source_id = ad_id or media_path
    sha_note = f" (sha256={sha256[:12]})" if sha256 else ""
    refs = [
        EvidenceRef(
            source_id=source_id,
            detail=f"Image asset path: {media_path}{sha_note}",
        ),
        *extra_evidence_refs,
    ]
    return CreativeRecommendationRecord(
        ad_variant_id=ad_id,
        element=element,
        current_state=current_state,
        proposed_change=proposed_change,
        reference=reference or media_path,
        source_id=source_id,
        expected_metric=expected_metric,
        is_hypothesis=True,
        evidence_refs=refs,
        reason=reason,
    )


def to_creative_recommendations(
    records: Sequence[CreativeRecommendationRecord],
) -> list[CreativeRecommendation]:
    """Project rich internal records to output-schema ``CreativeRecommendation`` items."""
    return [record.to_creative_recommendation() for record in records]


def collect_evidence_refs(
    records: Sequence[CreativeRecommendationRecord],
) -> list[EvidenceRef]:
    """Collect and deduplicate ``EvidenceRef`` items across recommendation records."""
    seen: set[tuple[str, str]] = set()
    collected: list[EvidenceRef] = []
    for record in records:
        for ref in record.evidence_refs:
            key = (ref.source_id, ref.detail)
            if key not in seen:
                seen.add(key)
                collected.append(ref)
    return collected
