"""Evidence registry, cutoff tracking, deduplication, and EvidenceRef validation."""

from __future__ import annotations

from datetime import date
from typing import Any, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from code.schemas import (
    ABTestRecord,
    AdLimit,
    AdVariant,
    CampaignBrief,
    CaseOutput,
    CaseScope,
    DeliveryRecord,
    EvidenceRef,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)

CutoffStatus = Literal["available", "excluded_after_cutoff", "pending"]
EvidenceKind = Literal["observed", "pending", "proposed", "forecast"]
RecordType = Literal[
    "case",
    "brief",
    "scope",
    "ad",
    "delivery",
    "outcome_report",
    "secondary_report",
    "ad_limit",
    "ab_test",
    "video_segment",
    "media",
    "other",
]

_ID_FIELDS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "scope_id",
    "ad_id",
    "delivery_id",
    "report_id",
    "limit_id",
    "comparison_id",
    "segment_report_id",
    "media_path",
)


class EvidenceRecord(BaseModel):
    """Canonical registered evidence item tracked by EvidenceManager."""

    source_id: str
    record_type: RecordType
    cutoff_status: CutoffStatus = "available"
    evidence_kind: EvidenceKind = "observed"
    case_id: Optional[str] = None
    campaign_id: Optional[str] = None
    scope_id: Optional[str] = None
    ad_id: Optional[str] = None
    delivery_id: Optional[str] = None
    report_id: Optional[str] = None
    limit_id: Optional[str] = None
    comparison_id: Optional[str] = None
    segment_report_id: Optional[str] = None
    media_path: Optional[str] = None
    as_of: Optional[date] = None
    reported_on: Optional[date] = None
    effective_on: Optional[date] = None
    settles_on: Optional[date] = None
    detail: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source_id")
    @classmethod
    def _non_empty_source_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("EvidenceRecord.source_id must be non-empty")
        return cleaned


class EvidenceValidationResult(BaseModel):
    """Outcome of validating final-plan EvidenceRef entries against registered evidence."""

    is_valid: bool
    checked_count: int
    unknown_source_ids: list[str] = Field(default_factory=list)
    excluded_source_ids: list[str] = Field(default_factory=list)
    pending_source_ids: list[str] = Field(default_factory=list)
    duplicate_source_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EvidenceManager:
    """In-memory per-case registry for retrieved evidence and provenance validation.

    Tracks retrieved records across all dataset tables and media assets, records
    ``as_of`` cutoff status (``available``, ``excluded_after_cutoff``, ``pending``),
    deduplicates by ``source_id``, distinguishes ``observed`` vs ``pending`` vs
    ``proposed``/``forecast`` evidence, and validates that every
    ``EvidenceRef.source_id`` in a final plan exists in registered evidence.
    """

    def __init__(self, as_of: Optional[date] = None) -> None:
        self.as_of: Optional[date] = as_of
        self._records: dict[str, EvidenceRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, source_id: str) -> bool:
        return source_id in self._records

    def register(self, record: EvidenceRecord) -> EvidenceRecord:
        """Register an ``EvidenceRecord``, deduplicating by ``source_id``."""
        existing = self._records.get(record.source_id)
        if existing is None:
            self._records[record.source_id] = record
            return record

        updates: dict[str, Any] = {}
        for field_name in _ID_FIELDS + (
            "as_of",
            "reported_on",
            "effective_on",
            "settles_on",
            "detail",
        ):
            if getattr(existing, field_name) is None:
                incoming_val = getattr(record, field_name)
                if incoming_val is not None:
                    updates[field_name] = incoming_val

        if record.metadata:
            merged_meta = dict(existing.metadata)
            merged_meta.update(record.metadata)
            updates["metadata"] = merged_meta

        # Preserve excluded_after_cutoff if either registration marks it excluded.
        if (
            existing.cutoff_status != "excluded_after_cutoff"
            and record.cutoff_status == "excluded_after_cutoff"
        ):
            updates["cutoff_status"] = "excluded_after_cutoff"

        merged = existing.model_copy(update=updates) if updates else existing
        self._records[record.source_id] = merged
        return merged

    def register_many(self, records: Iterable[EvidenceRecord]) -> list[EvidenceRecord]:
        """Register multiple ``EvidenceRecord`` items and return canonical records."""
        return [self.register(rec) for rec in records]

    # ------------------------------------------------------------------
    # Typed dataset registration helpers
    # ------------------------------------------------------------------

    def register_request(self, request: MarketingRequest) -> EvidenceRecord:
        """Register a ``MarketingRequest`` keyed by ``case_id``."""
        if self.as_of is None:
            self.as_of = request.as_of
        return self.register(
            EvidenceRecord(
                source_id=request.case_id,
                record_type="case",
                cutoff_status="available",
                evidence_kind="observed",
                case_id=request.case_id,
                campaign_id=request.campaign_id,
                as_of=request.as_of,
                detail=f"Budget ${request.budget_usd:g}, objective {request.objective}, cutoff {request.as_of.isoformat()}",
            )
        )

    def register_brief(
        self,
        brief: CampaignBrief,
        *,
        case_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a ``CampaignBrief`` keyed by ``campaign_id``."""
        return self.register(
            EvidenceRecord(
                source_id=brief.campaign_id,
                record_type="brief",
                cutoff_status="available",
                evidence_kind="observed",
                case_id=case_id,
                campaign_id=brief.campaign_id,
                media_path=brief.file_path,
                detail=brief.title,
            )
        )

    def register_scope(
        self,
        scope: CaseScope,
        *,
        case_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a ``CaseScope`` keyed by ``scope_id``."""
        return self.register(
            EvidenceRecord(
                source_id=scope.scope_id,
                record_type="scope",
                cutoff_status="available",
                evidence_kind="observed",
                case_id=scope.case_id or case_id,
                scope_id=scope.scope_id,
            )
        )

    def register_ad(
        self,
        ad: AdVariant,
        *,
        register_media_asset: bool = True,
    ) -> EvidenceRecord:
        """Register an ``AdVariant`` keyed by ``ad_id`` (and optional ``media_path``)."""
        record = self.register(
            EvidenceRecord(
                source_id=ad.ad_id,
                record_type="ad",
                cutoff_status="available",
                evidence_kind="observed",
                campaign_id=ad.campaign_id,
                ad_id=ad.ad_id,
                media_path=ad.media_path,
            )
        )
        if register_media_asset and ad.media_path:
            for path_entry in ad.media_path.splitlines():
                cleaned = path_entry.strip()
                if cleaned:
                    self.register_media(cleaned, ad_id=ad.ad_id, campaign_id=ad.campaign_id)
        return record

    def register_media(
        self,
        media_path: str,
        *,
        ad_id: Optional[str] = None,
        campaign_id: Optional[str] = None,
        source_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a media asset path (image or video)."""
        cleaned_path = media_path.strip()
        return self.register(
            EvidenceRecord(
                source_id=(source_id or cleaned_path),
                record_type="media",
                cutoff_status="available",
                evidence_kind="observed",
                campaign_id=campaign_id,
                ad_id=ad_id,
                media_path=cleaned_path,
            )
        )

    def register_delivery(
        self,
        delivery: DeliveryRecord,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a ``DeliveryRecord`` keyed by ``delivery_id`` with cutoff tracking."""
        cutoff = as_of or self.as_of
        excluded = cutoff is not None and delivery.delivery_date > cutoff
        return self.register(
            EvidenceRecord(
                source_id=delivery.delivery_id,
                record_type="delivery",
                cutoff_status="excluded_after_cutoff" if excluded else "available",
                evidence_kind="observed",
                case_id=case_id,
                scope_id=delivery.scope_id,
                ad_id=delivery.ad_id,
                delivery_id=delivery.delivery_id,
                as_of=cutoff,
                reported_on=delivery.delivery_date,
            )
        )

    def register_outcome_report(
        self,
        report: OutcomeReport,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
        scope_id: Optional[str] = None,
        ad_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register an ``OutcomeReport`` keyed by ``report_id``."""
        cutoff = as_of or self.as_of
        if cutoff is not None and report.reported_on > cutoff:
            cutoff_status: CutoffStatus = "excluded_after_cutoff"
            evidence_kind: EvidenceKind = "pending" if report.count is None else "observed"
        elif report.count is None:
            cutoff_status = "pending"
            evidence_kind = "pending"
        else:
            cutoff_status = "available"
            evidence_kind = "observed"

        return self.register(
            EvidenceRecord(
                source_id=report.report_id,
                record_type="outcome_report",
                cutoff_status=cutoff_status,
                evidence_kind=evidence_kind,
                case_id=case_id,
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_id=report.delivery_id,
                report_id=report.report_id,
                as_of=cutoff,
                reported_on=report.reported_on,
                settles_on=report.settles_on,
            )
        )

    def register_secondary_report(
        self,
        report: SecondaryReport,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
        scope_id: Optional[str] = None,
        ad_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a ``SecondaryReport`` keyed by ``report_id``."""
        cutoff = as_of or self.as_of
        if cutoff is not None and report.reported_on > cutoff:
            cutoff_status: CutoffStatus = "excluded_after_cutoff"
            evidence_kind: EvidenceKind = (
                "pending" if report.numerator is None else "observed"
            )
        elif report.numerator is None:
            cutoff_status = "pending"
            evidence_kind = "pending"
        else:
            cutoff_status = "available"
            evidence_kind = "observed"

        return self.register(
            EvidenceRecord(
                source_id=report.report_id,
                record_type="secondary_report",
                cutoff_status=cutoff_status,
                evidence_kind=evidence_kind,
                case_id=case_id,
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_id=report.delivery_id,
                report_id=report.report_id,
                as_of=cutoff,
                reported_on=report.reported_on,
                settles_on=report.settles_on,
            )
        )

    def register_ad_limit(
        self,
        limit: AdLimit,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register an ``AdLimit`` keyed by ``limit_id`` with reported_on/effective_on checks."""
        cutoff = as_of or self.as_of
        excluded = cutoff is not None and (
            limit.reported_on > cutoff or limit.effective_on > cutoff
        )
        return self.register(
            EvidenceRecord(
                source_id=limit.limit_id,
                record_type="ad_limit",
                cutoff_status="excluded_after_cutoff" if excluded else "available",
                evidence_kind="observed",
                case_id=case_id,
                scope_id=limit.scope_id,
                ad_id=limit.ad_id,
                limit_id=limit.limit_id,
                as_of=cutoff,
                reported_on=limit.reported_on,
                effective_on=limit.effective_on,
                detail=limit.reason,
            )
        )

    def register_ab_test(
        self,
        record: ABTestRecord,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register an ``ABTestRecord`` keyed by ``comparison_id``."""
        cutoff = as_of or self.as_of
        excluded = cutoff is not None and record.reported_on > cutoff
        return self.register(
            EvidenceRecord(
                source_id=record.comparison_id,
                record_type="ab_test",
                cutoff_status="excluded_after_cutoff" if excluded else "available",
                evidence_kind="observed",
                case_id=case_id,
                delivery_id=record.delivery_id,
                comparison_id=record.comparison_id,
                as_of=cutoff,
                reported_on=record.reported_on,
                metadata={"arm_ids": [record.arm_id]},
            )
        )

    def register_video_segment(
        self,
        segment: VideoSegmentMetric,
        *,
        as_of: Optional[date] = None,
        case_id: Optional[str] = None,
        ad_id: Optional[str] = None,
    ) -> EvidenceRecord:
        """Register a ``VideoSegmentMetric`` keyed by ``segment_report_id``."""
        cutoff = as_of or self.as_of
        excluded = cutoff is not None and segment.reported_on > cutoff
        return self.register(
            EvidenceRecord(
                source_id=segment.segment_report_id,
                record_type="video_segment",
                cutoff_status="excluded_after_cutoff" if excluded else "available",
                evidence_kind="observed",
                case_id=case_id,
                ad_id=ad_id,
                delivery_id=segment.delivery_id,
                segment_report_id=segment.segment_report_id,
                as_of=cutoff,
                reported_on=segment.reported_on,
            )
        )

    def register_proposed_or_forecast(
        self,
        source_id: str,
        *,
        evidence_kind: Literal["proposed", "forecast"],
        record_type: RecordType = "other",
        case_id: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> EvidenceRecord:
        """Explicitly register a proposed or forecast item distinct from observed evidence."""
        return self.register(
            EvidenceRecord(
                source_id=source_id,
                record_type=record_type,
                cutoff_status="available",
                evidence_kind=evidence_kind,
                case_id=case_id,
                detail=detail,
            )
        )

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def has_source(self, source_id: str) -> bool:
        """Return True if ``source_id`` has been registered."""
        return source_id in self._records

    def get(self, source_id: str) -> Optional[EvidenceRecord]:
        """Return the registered ``EvidenceRecord`` for ``source_id``, or None."""
        return self._records.get(source_id)

    def all_records(self) -> list[EvidenceRecord]:
        """Return all deduplicated ``EvidenceRecord`` items in registration order."""
        return list(self._records.values())

    def available_records(self) -> list[EvidenceRecord]:
        """Return records with ``cutoff_status == 'available'``."""
        return [r for r in self._records.values() if r.cutoff_status == "available"]

    def pending_records(self) -> list[EvidenceRecord]:
        """Return records with ``cutoff_status == 'pending'``."""
        return [r for r in self._records.values() if r.cutoff_status == "pending"]

    def excluded_records(self) -> list[EvidenceRecord]:
        """Return records with ``cutoff_status == 'excluded_after_cutoff'``."""
        return [
            r for r in self._records.values() if r.cutoff_status == "excluded_after_cutoff"
        ]

    def observed_records(self) -> list[EvidenceRecord]:
        """Return records whose ``evidence_kind == 'observed'``."""
        return [r for r in self._records.values() if r.evidence_kind == "observed"]

    def proposed_or_forecast_records(self) -> list[EvidenceRecord]:
        """Return records whose ``evidence_kind`` is ``'proposed'`` or ``'forecast'``."""
        return [
            r
            for r in self._records.values()
            if r.evidence_kind in ("proposed", "forecast")
        ]

    def source_ids(
        self,
        *,
        cutoff_status: Optional[CutoffStatus] = None,
        evidence_kind: Optional[EvidenceKind] = None,
    ) -> set[str]:
        """Return registered ``source_id`` values, optionally filtered."""
        return {
            rec.source_id
            for rec in self._records.values()
            if (cutoff_status is None or rec.cutoff_status == cutoff_status)
            and (evidence_kind is None or rec.evidence_kind == evidence_kind)
        }

    # ------------------------------------------------------------------
    # Validation & deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def deduplicate_evidence_refs(refs: Sequence[EvidenceRef]) -> list[EvidenceRef]:
        """Deduplicate ``EvidenceRef`` items by ``source_id``, preserving first order."""
        seen: set[str] = set()
        deduped: list[EvidenceRef] = []
        for ref in refs:
            key = ref.source_id.strip()
            if key and key not in seen:
                seen.add(key)
                deduped.append(ref)
        return deduped

    def validate_evidence_refs(
        self,
        refs: Sequence[EvidenceRef],
        *,
        allow_excluded: bool = False,
        allow_pending: bool = True,
        allow_proposed_or_forecast: bool = False,
    ) -> EvidenceValidationResult:
        """Validate that every ``EvidenceRef.source_id`` exists in registered evidence."""
        unknown: list[str] = []
        excluded: list[str] = []
        pending: list[str] = []
        duplicates: list[str] = []
        errors: list[str] = []
        warnings: list[str] = []
        seen: set[str] = set()

        for idx, ref in enumerate(refs):
            sid = ref.source_id.strip()
            if not sid:
                errors.append(f"evidence_refs_json[{idx}] has empty source_id.")
                continue

            if sid in seen:
                duplicates.append(sid)
                warnings.append(f"Duplicate evidence_refs_json source_id '{sid}'.")
            seen.add(sid)

            if not ref.detail.strip():
                errors.append(f"EvidenceRef '{sid}' has empty detail.")

            record = self._records.get(sid)
            if record is None:
                unknown.append(sid)
                errors.append(
                    f"Unknown/fabricated EvidenceRef source_id '{sid}' not found in registered evidence."
                )
                continue

            if record.cutoff_status == "excluded_after_cutoff" and not allow_excluded:
                excluded.append(sid)
                errors.append(
                    f"EvidenceRef '{sid}' was excluded after as_of cutoff ({record.reported_on})."
                )

            if record.cutoff_status == "pending":
                pending.append(sid)
                if not allow_pending:
                    errors.append(
                        f"EvidenceRef '{sid}' is pending settlement (settles_on={record.settles_on})."
                    )

            if (
                record.evidence_kind in ("proposed", "forecast")
                and not allow_proposed_or_forecast
            ):
                errors.append(
                    f"EvidenceRef '{sid}' has evidence_kind='{record.evidence_kind}', not observed evidence."
                )

        return EvidenceValidationResult(
            is_valid=len(errors) == 0,
            checked_count=len(refs),
            unknown_source_ids=unknown,
            excluded_source_ids=excluded,
            pending_source_ids=pending,
            duplicate_source_ids=duplicates,
            errors=errors,
            warnings=warnings,
        )

    def assert_valid_evidence_refs(
        self,
        refs: Sequence[EvidenceRef],
        *,
        allow_excluded: bool = False,
        allow_pending: bool = True,
        allow_proposed_or_forecast: bool = False,
    ) -> None:
        """Raise ``ValueError`` if any ``EvidenceRef`` fails validation."""
        result = self.validate_evidence_refs(
            refs,
            allow_excluded=allow_excluded,
            allow_pending=allow_pending,
            allow_proposed_or_forecast=allow_proposed_or_forecast,
        )
        if not result.is_valid:
            raise ValueError("; ".join(result.errors))

    def validate_case_output(
        self,
        case_output: CaseOutput,
        *,
        allow_excluded: bool = False,
        allow_pending: bool = True,
    ) -> EvidenceValidationResult:
        """Validate ``case_output.evidence_refs_json`` and analyzed ``comparison_id``s."""
        result = self.validate_evidence_refs(
            case_output.evidence_refs_json,
            allow_excluded=allow_excluded,
            allow_pending=allow_pending,
        )
        errors = list(result.errors)
        unknown = list(result.unknown_source_ids)

        for comp in case_output.comparisons_json:
            if comp.status == "analyzed" and comp.comparison_id:
                rec = self._records.get(comp.comparison_id)
                if rec is None:
                    unknown.append(comp.comparison_id)
                    errors.append(
                        f"Analyzed comparison_id '{comp.comparison_id}' not found in registered evidence."
                    )
                elif rec.cutoff_status == "excluded_after_cutoff" and not allow_excluded:
                    errors.append(
                        f"Analyzed comparison_id '{comp.comparison_id}' was excluded after as_of cutoff."
                    )

        return result.model_copy(
            update={
                "is_valid": len(errors) == 0,
                "unknown_source_ids": unknown,
                "errors": errors,
            }
        )
