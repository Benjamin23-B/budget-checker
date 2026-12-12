"""Independent evidence evaluator: repository linkage, source_ids, and cutoff compliance."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

from code.evaluator.evaluation_report import DimensionEvalResult, compute_status
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_limits,
    get_ads_for_campaign,
    get_campaign_brief,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_peer_scopes_for_campaign,
    get_secondary_by_deliveries,
    get_video_segments_by_deliveries,
)
from code.schemas import CaseOutput, MarketingRequest

_FAR_FUTURE = date(9999, 12, 31)


def evaluate_evidence(
    request: MarketingRequest,
    output: CaseOutput,
    *,
    briefs_dir: Optional[Path] = None,
) -> DimensionEvalResult:
    """Independently verify case/campaign/brief/scope/ad linkage, source_ids, and cutoff compliance."""
    errors: list[str] = []
    warnings: list[str] = []

    case_scopes = get_case_scopes(request.case_id)
    peer_scopes = get_peer_scopes_for_campaign(request.campaign_id)
    ads = get_ads_for_campaign(request.campaign_id)
    brief = get_campaign_brief(request.campaign_id, briefs_dir=briefs_dir)

    if not case_scopes:
        errors.append(f"No case_scopes found for case_id={request.case_id!r}.")
    if not ads:
        errors.append(f"No ads found for campaign_id={request.campaign_id!r}.")
    if brief is None:
        errors.append(f"No campaign brief found for campaign_id={request.campaign_id!r}.")

    case_scope_ids = {s.scope_id for s in case_scopes}
    all_scope_ids = [s.scope_id for s in case_scopes] + [s.scope_id for s in peer_scopes]
    campaign_ad_ids = {a.ad_id for a in ads}

    # Query pre-cutoff records (as_of)
    valid_deliveries = get_deliveries_by_scopes(all_scope_ids, request.as_of)
    valid_delivery_ids = [d.delivery_id for d in valid_deliveries]
    valid_outcomes = get_outcomes_by_deliveries(valid_delivery_ids, request.as_of)
    valid_secondary = get_secondary_by_deliveries(valid_delivery_ids, request.as_of)
    valid_limits = get_ad_limits(list(case_scope_ids), request.as_of)
    valid_ab_tests = get_ab_tests_by_deliveries(valid_delivery_ids, request.as_of)
    valid_video_segments = get_video_segments_by_deliveries(valid_delivery_ids, request.as_of)

    # Query all records without as_of cutoff to detect post-cutoff leakage
    all_deliveries = get_deliveries_by_scopes(all_scope_ids, _FAR_FUTURE)
    all_delivery_ids = [d.delivery_id for d in all_deliveries]
    all_outcomes = get_outcomes_by_deliveries(all_delivery_ids, _FAR_FUTURE)
    all_secondary = get_secondary_by_deliveries(all_delivery_ids, _FAR_FUTURE)
    all_limits = get_ad_limits(list(case_scope_ids), _FAR_FUTURE)
    all_ab_tests = get_ab_tests_by_deliveries(all_delivery_ids, _FAR_FUTURE)
    all_video_segments = get_video_segments_by_deliveries(all_delivery_ids, _FAR_FUTURE)

    valid_source_ids: set[str] = {request.case_id, request.campaign_id}
    if brief is not None and brief.file_path:
        valid_source_ids.add(brief.file_path)
        valid_source_ids.add(Path(brief.file_path).name)
    valid_source_ids.update(all_scope_ids)
    valid_source_ids.update(campaign_ad_ids)
    for ad in ads:
        if ad.media_path:
            valid_source_ids.add(ad.media_path)
    valid_source_ids.update(d.delivery_id for d in valid_deliveries)
    valid_source_ids.update(o.report_id for o in valid_outcomes)
    valid_source_ids.update(s.report_id for s in valid_secondary)
    valid_source_ids.update(l.limit_id for l in valid_limits)
    valid_source_ids.update(ab.comparison_id for ab in valid_ab_tests)
    valid_source_ids.update(v.segment_report_id for v in valid_video_segments)

    post_cutoff_ids: set[str] = set()
    post_cutoff_ids.update(
        d.delivery_id for d in all_deliveries if d.delivery_date > request.as_of
    )
    post_cutoff_ids.update(
        o.report_id for o in all_outcomes if o.reported_on > request.as_of
    )
    post_cutoff_ids.update(
        s.report_id for s in all_secondary if s.reported_on > request.as_of
    )
    post_cutoff_ids.update(
        l.limit_id
        for l in all_limits
        if l.reported_on > request.as_of or l.effective_on > request.as_of
    )
    valid_ab_ids = {ab.comparison_id for ab in valid_ab_tests}
    post_cutoff_ids.update(
        ab.comparison_id
        for ab in all_ab_tests
        if ab.reported_on > request.as_of and ab.comparison_id not in valid_ab_ids
    )
    post_cutoff_ids.update(
        v.segment_report_id
        for v in all_video_segments
        if v.reported_on > request.as_of
    )
    post_cutoff_ids -= valid_source_ids

    # Verify linkage of allocations_json and decision_metrics_json
    for idx, alloc in enumerate(output.allocations_json):
        if alloc.ad_variant_id not in campaign_ad_ids:
            errors.append(
                f"allocations_json[{idx}]: ad_variant_id {alloc.ad_variant_id!r} "
                f"is not linked to campaign {request.campaign_id!r}."
            )
        if alloc.scope.scope_id not in case_scope_ids:
            errors.append(
                f"allocations_json[{idx}]: scope_id {alloc.scope.scope_id!r} "
                f"is not linked to case {request.case_id!r}."
            )

    for idx, dm in enumerate(output.decision_metrics_json):
        if dm.ad_variant_id not in campaign_ad_ids:
            errors.append(
                f"decision_metrics_json[{idx}]: ad_variant_id {dm.ad_variant_id!r} "
                f"is not linked to campaign {request.campaign_id!r}."
            )
        if dm.scope.scope_id not in case_scope_ids:
            errors.append(
                f"decision_metrics_json[{idx}]: scope_id {dm.scope.scope_id!r} "
                f"is not linked to case {request.case_id!r}."
            )

    # Verify evidence_refs_json source_ids and zero post-cutoff usage
    if not output.evidence_refs_json:
        errors.append("evidence_refs_json is empty.")

    seen_refs: set[str] = set()
    for idx, ref in enumerate(output.evidence_refs_json):
        sid = ref.source_id.strip()
        if not sid:
            errors.append(f"evidence_refs_json[{idx}]: empty source_id.")
            continue
        if sid in seen_refs:
            warnings.append(f"evidence_refs_json[{idx}]: duplicate source_id {sid!r}.")
        seen_refs.add(sid)

        if sid in post_cutoff_ids:
            errors.append(
                f"evidence_refs_json[{idx}]: post-cutoff evidence leakage detected for source_id {sid!r} "
                f"(after as_of={request.as_of.isoformat()})."
            )
        elif sid not in valid_source_ids:
            errors.append(
                f"evidence_refs_json[{idx}]: unknown or unlinked source_id {sid!r}."
            )

    # Verify analyzed comparisons do not reference post-cutoff comparison_ids
    for idx, comp in enumerate(output.comparisons_json):
        if comp.status == "analyzed" and comp.comparison_id:
            if comp.comparison_id in post_cutoff_ids:
                errors.append(
                    f"comparisons_json[{idx}]: post-cutoff A/B comparison {comp.comparison_id!r} used."
                )
            elif comp.comparison_id not in valid_ab_ids:
                errors.append(
                    f"comparisons_json[{idx}]: comparison_id {comp.comparison_id!r} not found in pre-cutoff ab_tests."
                )

    return DimensionEvalResult(
        status=compute_status(errors, warnings),
        errors=errors,
        warnings=warnings,
    )
