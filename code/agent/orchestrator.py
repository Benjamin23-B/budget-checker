"""End-to-end per-case and batch campaign decision orchestrator."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from code.agent.evidence_manager import EvidenceManager
from code.agent.llm_client import GeminiPlannerClient, LLMCallResult
from code.analytics.budget_optimizer import (
    BudgetOptimizationResult,
    optimize_budget,
)
from code.analytics.constraint_engine import (
    CandidateConstraintEvaluation,
    evaluate_case_constraints,
)
from code.analytics.experiment_analyzer import (
    CompletedExperimentAnalysis,
    analyze_completed_experiments,
    build_proposed_test_design,
)
from code.analytics.metrics import (
    PlacementMetrics,
    aggregate_placement_metrics,
    build_decision_metric_item,
)
from code.analytics.objective_engine import compute_primary_metric
from code.creative.copy_inspector import inspect_ad_copy
from code.creative.creative_recommender import build_video_segment_recommendation
from code.creative.image_inspector import inspect_image_asset
from code.creative.video_inspector import inspect_video
from code.observability.token_tracker import TokenTracker
from code.observability.trace_logger import CaseTrace, EvidenceTraceSummary, TraceLogger
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_limits,
    get_ads_for_campaign,
    get_campaign_brief,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
    get_video_segments_by_deliveries,
)
from code.schemas import (
    ABTestRecord,
    AdLimit,
    AdVariant,
    CampaignBrief,
    CaseOutput,
    CaseScope,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    DeliveryRecord,
    EvidenceRef,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)

logger = logging.getLogger(__name__)


class BatchRunResult(BaseModel):
    """Summary of a batch orchestrator run across multiple requests."""

    outputs: list[CaseOutput] = Field(default_factory=list)
    failed_cases: dict[str, str] = Field(default_factory=dict)
    total_requests: int = 0
    succeeded_count: int = 0
    failed_count: int = 0


def _build_evidence_trace_summary(evidence: EvidenceManager) -> EvidenceTraceSummary:
    available_ids = [r.source_id for r in evidence.available_records()]
    excluded_ids = [r.source_id for r in evidence.excluded_records()]
    pending_ids = [r.source_id for r in evidence.pending_records()]
    cutoff_decisions = [
        {
            "source_id": r.source_id,
            "record_type": r.record_type,
            "cutoff_status": r.cutoff_status,
            "evidence_kind": r.evidence_kind,
            "reported_on": r.reported_on.isoformat() if r.reported_on else None,
            "settles_on": r.settles_on.isoformat() if r.settles_on else None,
        }
        for r in evidence.all_records()
    ]
    return EvidenceTraceSummary(
        available_ids=available_ids,
        excluded_after_cutoff_ids=excluded_ids,
        pending_ids=pending_ids,
        cutoff_decisions=cutoff_decisions,
    )


def _build_deterministic_evidence_refs(
    *,
    request: MarketingRequest,
    scopes: Sequence[CaseScope],
    deliveries: Sequence[DeliveryRecord],
    placements: Sequence[PlacementMetrics],
    ad_limits: Sequence[AdLimit],
    completed_experiments: Sequence[CompletedExperimentAnalysis],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    creative_recs: Sequence[CreativeRecommendation],
    video_segment_ids_by_ad: dict[str, list[str]],
    evidence: EvidenceManager,
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = [
        EvidenceRef(
            source_id=request.case_id,
            detail=(
                f"Budget ${request.budget_usd:g}, objective {request.objective}, "
                f"secondary {request.secondary_metric} {request.secondary_operator} "
                f"{request.secondary_limit_pct:g}%, cutoff {request.as_of.isoformat()}."
            ),
        )
    ]

    scopes_by_id = {s.scope_id: s for s in scopes}
    for scope in scopes:
        elig_str = "Eligible" if scope.eligible == 1 else "Ineligible"
        cap_str = (
            f"spend cap ${scope.max_spend_usd:g}"
            if scope.max_spend_usd is not None
            else "no explicit scope cap"
        )
        refs.append(
            EvidenceRef(
                source_id=scope.scope_id,
                detail=f"{elig_str} placement in {scope.region} ({scope.platform}/{scope.channel}); {cap_str}.",
            )
        )

    outcomes_by_id = {o.report_id: o for o in outcome_reports}
    secondary_by_id = {s.report_id: s for s in secondary_reports}
    deliveries_by_id = {d.delivery_id: d for d in deliveries}

    for placement in placements:
        scope = scopes_by_id.get(placement.scope_id)
        region = scope.region if scope else placement.scope_id
        for did in placement.delivery_ids:
            deliv = deliveries_by_id.get(did)
            if deliv is not None and did in evidence:
                refs.append(
                    EvidenceRef(
                        source_id=did,
                        detail=(
                            f"{deliv.ad_id} ran in {region} on {deliv.delivery_date.isoformat()}: "
                            f"${deliv.spend_usd:g} spent, {deliv.impressions} impressions, {deliv.clicks} clicks."
                        ),
                    )
                )
        for rid in placement.outcome_report_ids:
            rep = outcomes_by_id.get(rid)
            if rep is not None and rid in evidence:
                cnt = f"{rep.count} outcomes" if rep.count is not None else "pending count"
                refs.append(
                    EvidenceRef(
                        source_id=rid,
                        detail=f"{region} {placement.ad_id} {rep.event} report ({cnt}).",
                    )
                )
        for rid in placement.secondary_report_ids:
            rep = secondary_by_id.get(rid)
            if rep is not None and rid in evidence:
                if rep.numerator is not None:
                    detail = f"{rep.metric}: {rep.numerator} of {rep.denominator} over {rep.window_days} days."
                else:
                    settle = rep.settles_on.isoformat() if rep.settles_on else "unknown"
                    detail = f"{rep.metric} pending settlement (expected {settle})."
                refs.append(EvidenceRef(source_id=rid, detail=detail))

    for lim in ad_limits:
        if lim.limit_id in evidence:
            refs.append(
                EvidenceRef(
                    source_id=lim.limit_id,
                    detail=f"{lim.ad_id} in {lim.scope_id} capped at ${lim.max_spend_usd:g} ({lim.reason}).",
                )
            )

    for exp in completed_experiments:
        if exp.comparison_id in evidence:
            refs.append(
                EvidenceRef(
                    source_id=exp.comparison_id,
                    detail=f"Completed A/B comparison {exp.comparison_id} ({', '.join(exp.comparison_result.varied)}).",
                )
            )

    for rec in creative_recs:
        if rec.ad_variant_id and rec.ad_variant_id in video_segment_ids_by_ad:
            for seg_id in video_segment_ids_by_ad[rec.ad_variant_id]:
                if seg_id in evidence:
                    refs.append(
                        EvidenceRef(
                            source_id=seg_id,
                            detail=f"Video segment evidence for {rec.ad_variant_id} ({rec.reference or rec.element}).",
                        )
                    )

    return EvidenceManager.deduplicate_evidence_refs(refs)


def _build_deterministic_rationale(
    request: MarketingRequest,
    opt_result: BudgetOptimizationResult,
    completed_experiments: Sequence[CompletedExperimentAnalysis],
) -> str:
    """Construct a concise, grounded rationale when live LLM synthesis is disabled or unavailable."""
    parts: list[str] = []
    if opt_result.allocations:
        alloc_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd:g})"
            for a in opt_result.allocations
        )
        parts.append(
            f"Allocate ${opt_result.allocated_budget_usd:g} of ${request.budget_usd:g} to {alloc_desc}."
        )
    else:
        parts.append(
            f"Allocate $0 of ${request.budget_usd:g} because no candidate met all eligibility, "
            f"confirmed primary outcome, and {request.secondary_metric} ({request.secondary_operator} "
            f"{request.secondary_limit_pct:g}%) requirements by {request.as_of.isoformat()}."
        )

    if opt_result.unallocated_budget_usd > 0 and opt_result.unallocated_reasons:
        reason_text = "; ".join(r.detail for r in opt_result.unallocated_reasons[:2])
        parts.append(
            f"${opt_result.unallocated_budget_usd:g} remains unallocated: {reason_text}"
        )

    if completed_experiments:
        parts.append(completed_experiments[0].finding)

    return " ".join(parts)


class CampaignOrchestrator:
    """Orchestrates deterministic analytics, creative/experiment inspection, LLM synthesis, and tracing."""

    def __init__(
        self,
        *,
        llm_client: Optional[GeminiPlannerClient] = None,
        trace_logger: Optional[TraceLogger] = None,
        token_tracker: Optional[TokenTracker] = None,
        live_llm: bool = False,
        live_vision: bool = False,
    ) -> None:
        self.token_tracker = token_tracker or TokenTracker()
        self.trace_logger = trace_logger or TraceLogger()
        self.live_llm = live_llm
        self.live_vision = live_vision
        self.llm_client = llm_client or GeminiPlannerClient(
            token_tracker=self.token_tracker,
            live_llm=live_llm,
        )

    def run_case(self, request: MarketingRequest) -> CaseOutput:
        """Execute the full end-to-end decision pipeline for a single MarketingRequest."""
        start_time = time.perf_counter()
        self.token_tracker.register_case(request.case_id)
        evidence = EvidenceManager(as_of=request.as_of)
        evidence.register_request(request)

        # 1. Load & register all evidence filtered by as_of
        brief: Optional[CampaignBrief] = get_campaign_brief(request.campaign_id)
        if brief is not None:
            evidence.register_brief(brief, case_id=request.case_id)

        scopes: list[CaseScope] = get_case_scopes(request.case_id)
        for scope in scopes:
            evidence.register_scope(scope, case_id=request.case_id)
        scopes_by_id = {s.scope_id: s for s in scopes}

        ads: list[AdVariant] = get_ads_for_campaign(request.campaign_id)
        for ad in ads:
            evidence.register_ad(ad, register_media_asset=True)
        ads_by_id = {a.ad_id: a for a in ads}

        scope_ids = [s.scope_id for s in scopes]
        deliveries: list[DeliveryRecord] = get_deliveries_by_scopes(scope_ids, request.as_of)
        for deliv in deliveries:
            evidence.register_delivery(deliv, as_of=request.as_of, case_id=request.case_id)
        deliveries_by_id = {d.delivery_id: d for d in deliveries}
        delivery_ids = [d.delivery_id for d in deliveries]

        outcomes: list[OutcomeReport] = get_outcomes_by_deliveries(delivery_ids, request.as_of)
        for rep in outcomes:
            deliv = deliveries_by_id.get(rep.delivery_id)
            evidence.register_outcome_report(
                rep,
                as_of=request.as_of,
                case_id=request.case_id,
                scope_id=deliv.scope_id if deliv else None,
                ad_id=deliv.ad_id if deliv else None,
            )

        secondary_reports: list[SecondaryReport] = get_secondary_by_deliveries(
            delivery_ids, request.as_of
        )
        for sec in secondary_reports:
            deliv = deliveries_by_id.get(sec.delivery_id)
            evidence.register_secondary_report(
                sec,
                as_of=request.as_of,
                case_id=request.case_id,
                scope_id=deliv.scope_id if deliv else None,
                ad_id=deliv.ad_id if deliv else None,
            )

        ad_limits: list[AdLimit] = get_ad_limits(scope_ids, request.as_of)
        for lim in ad_limits:
            evidence.register_ad_limit(lim, as_of=request.as_of, case_id=request.case_id)

        ab_tests: list[ABTestRecord] = get_ab_tests_by_deliveries(delivery_ids, request.as_of)
        for ab in ab_tests:
            evidence.register_ab_test(ab, as_of=request.as_of, case_id=request.case_id)

        video_segments: list[VideoSegmentMetric] = get_video_segments_by_deliveries(
            delivery_ids, request.as_of
        )
        video_segment_ids_by_ad: dict[str, list[str]] = {}
        for seg in video_segments:
            deliv = deliveries_by_id.get(seg.delivery_id)
            ad_id = deliv.ad_id if deliv else None
            evidence.register_video_segment(
                seg, as_of=request.as_of, case_id=request.case_id, ad_id=ad_id
            )
            if ad_id:
                video_segment_ids_by_ad.setdefault(ad_id, []).append(seg.segment_report_id)

        # 2. Deterministic metrics, objective, constraints
        placements = aggregate_placement_metrics(
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondary_reports,
            success_event=request.success_event,
            secondary_metric=request.secondary_metric,
            as_of=request.as_of,
        )
        constraints: list[CandidateConstraintEvaluation] = evaluate_case_constraints(
            request=request,
            scopes=scopes,
            deliveries=deliveries,
            secondary_reports=secondary_reports,
            ad_limits=ad_limits,
        )
        decision_metrics: list[DecisionMetricItem] = [
            build_decision_metric_item(
                placement=p,
                primary=compute_primary_metric(p, request, ad_limits),
                secondary_metric=request.secondary_metric,
                secondary_operator=request.secondary_operator,
                secondary_limit_pct=request.secondary_limit_pct,
            )
            for p in placements
        ]

        # 3. Deterministic budget optimizer
        opt_result = optimize_budget(
            request=request,
            scopes=scopes,
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondary_reports,
            ad_limits=ad_limits,
        )

        # 4. Experiment analyzer
        completed_experiments = analyze_completed_experiments(
            ab_records=ab_tests,
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondary_reports,
            request=request,
            scopes_by_id=scopes_by_id,
            ads_by_id=ads_by_id,
            ad_limits=ad_limits,
        )
        comparisons: list[ComparisonItem] = [
            exp.comparison_result.to_comparison_item() for exp in completed_experiments
        ]

        # 5. Creative inspection (copy, image provenance, video segments)
        creative_findings: list[dict[str, Any]] = []
        creative_recommendations: list[CreativeRecommendation] = []
        client_ads = [a for a in ads if a.ad_source == "client"]

        for ad in client_ads:
            copy_res = inspect_ad_copy(ad)
            finding: dict[str, Any] = {
                "ad_id": ad.ad_id,
                "opening_hook": copy_res.opening_hook,
                "cta": ad.cta,
                "media_path": ad.media_path,
            }
            ad_deliv_ids = [d.delivery_id for d in deliveries if d.ad_id == ad.ad_id]
            ad_segments = [s for s in video_segments if s.delivery_id in ad_deliv_ids]
            if ad.media_path and ad.media_path.lower().endswith((".mp4", ".mov", ".webm")):
                vid_res = inspect_video(
                    ad_id=ad.ad_id,
                    media_path=ad.media_path,
                    segment_metrics=ad_segments,
                    as_of=request.as_of,
                    live_llm=self.live_vision,
                )
                finding["video_exists"] = vid_res.asset.exists
                finding["video_segments_count"] = len(vid_res.segment_analysis.segments)
                if vid_res.segment_analysis.peak_cta_segment is not None:
                    peak = vid_res.segment_analysis.peak_cta_segment
                    finding["peak_cta_segment"] = {
                        "segment_report_id": peak.segment_report_id,
                        "timestamp_range": peak.timestamp_range,
                        "cta_clicks": peak.cta_clicks,
                    }
                    if any(
                        kw in request.question.lower()
                        for kw in ("opening", "video", "creative", "timestamp", "test")
                    ):
                        rec_record = build_video_segment_recommendation(
                            vid_res,
                            proposed_change=(
                                f"Test moving the high-CTA moment ({peak.timestamp_range}) earlier as the video opening."
                            ),
                            expected_metric=request.objective,
                        )
                        creative_recommendations.append(rec_record.to_creative_recommendation())
            elif ad.media_path:
                img_prov = inspect_image_asset(
                    ad_id=ad.ad_id,
                    media_path=ad.media_path,
                    visual_inspect=self.live_vision,
                )
                finding["image_exists"] = img_prov.exists
            creative_findings.append(finding)

        # 6. LLM reasoning (bounded by deterministic facts)
        llm_payload: dict[str, Any] = {
            "request": request.model_dump(mode="json"),
            "brief_title": brief.title if brief else None,
            "brief_summary": brief.summary if brief else None,
            "allocations": [a.model_dump(mode="json") for a in opt_result.allocations],
            "unallocated_budget_usd": opt_result.unallocated_budget_usd,
            "unallocated_reasons": [
                r.model_dump(mode="json") for r in opt_result.unallocated_reasons
            ],
            "decision_metrics": [m.model_dump(mode="json") for m in decision_metrics],
            "completed_comparisons": [c.model_dump(mode="json") for c in comparisons],
            "creative_findings": creative_findings,
            "registered_evidence_ids": sorted(evidence.source_ids()),
        }
        llm_result: LLMCallResult = self.llm_client.generate_plan_synthesis(
            case_id=request.case_id,
            input_payload=llm_payload,
        )

        # Build valid video segment timestamp lookup per ad_id (normalized dash)
        from code.creative.video_inspector import format_segment_range
        valid_video_ranges: dict[str, set[str]] = {}
        deliv_to_ad = {d.delivery_id: d.ad_id for d in deliveries}
        for seg in video_segments:
            ad_id_key = deliv_to_ad.get(seg.delivery_id)
            if ad_id_key:
                valid_video_ranges.setdefault(ad_id_key, set()).add(
                    format_segment_range(seg.segment_start_ms, seg.segment_end_ms).replace("\u2013", "-")
                )

        rationale = _build_deterministic_rationale(request, opt_result, completed_experiments)
        llm_evidence_refs: list[EvidenceRef] = []
        if llm_result.output is not None:
            if llm_result.output.rationale.strip():
                rationale = llm_result.output.rationale.strip()
            if llm_result.output.creative_recommendations:
                validated_llm_recs: list[CreativeRecommendation] = []
                for rec in llm_result.output.creative_recommendations:
                    if rec.ad_variant_id is not None and rec.ad_variant_id not in ads_by_id:
                        continue
                    if rec.reference:
                        norm_ref = rec.reference.strip().replace("\u2013", "-").replace("\u2014", "-")
                        # If reference looks like a timestamp range, verify it against pre-cutoff video_segment_metrics
                        if ":" in norm_ref and "-" in norm_ref:
                            allowed = valid_video_ranges.get(rec.ad_variant_id or "", set())
                            if norm_ref not in allowed:
                                continue
                    rec_source_id = getattr(rec, "source_id", None)
                    if rec_source_id and rec_source_id not in evidence:
                        if rec.ad_variant_id and rec.ad_variant_id in evidence:
                            rec = rec.model_copy(update={"source_id": rec.ad_variant_id})
                        else:
                            rec = rec.model_copy(update={"source_id": None})
                    validated_llm_recs.append(rec)
                if validated_llm_recs:
                    creative_recommendations = validated_llm_recs
            for proposed in llm_result.output.proposed_tests:
                # Enforce proposed-test invariants & enrich with deterministic feasibility
                design = build_proposed_test_design(
                    request=request,
                    hypothesis=proposed.finding or "Proposed follow-up test",
                    control_arm=proposed.arms[0] if len(proposed.arms) > 0 else "control",
                    treatment_arm=proposed.arms[1] if len(proposed.arms) > 1 else "treatment",
                    varied=proposed.varied,
                    held_fixed=proposed.held_fixed,
                    decision_rule=proposed.decision_rule or "Switch if primary improves and secondary passes.",
                    evidence_gap="Evaluated via proposed test design.",
                    unallocated_budget_usd=opt_result.unallocated_budget_usd,
                )
                comparisons.append(design.to_comparison_item())
            for ref in llm_result.output.additional_evidence_refs:
                if ref.source_id in evidence:
                    llm_evidence_refs.append(ref)

        # 7. EvidenceRef assembly & validation
        det_refs = _build_deterministic_evidence_refs(
            request=request,
            scopes=scopes,
            deliveries=deliveries,
            placements=placements,
            ad_limits=ad_limits,
            completed_experiments=completed_experiments,
            outcome_reports=outcomes,
            secondary_reports=secondary_reports,
            creative_recs=creative_recommendations,
            video_segment_ids_by_ad=video_segment_ids_by_ad,
            evidence=evidence,
        )
        all_refs = EvidenceManager.deduplicate_evidence_refs(det_refs + llm_evidence_refs)

        case_output = CaseOutput(
            case_id=request.case_id,
            allocations_json=opt_result.allocations,
            unallocated_budget_usd=opt_result.unallocated_budget_usd,
            decision_metrics_json=decision_metrics,
            creative_recommendations_json=creative_recommendations,
            comparisons_json=comparisons,
            evidence_refs_json=all_refs,
            rationale=rationale,
        )

        validation = evidence.validate_case_output(case_output)

        # 8. Trace logging
        llm_call_trace: list[dict[str, Any]] = []
        if llm_result.used_live_llm or llm_result.cache_hit or llm_result.error:
            llm_call_trace.append(
                {
                    "model_name": llm_result.model_name,
                    "prompt_version": llm_result.prompt_version,
                    "used_live_llm": llm_result.used_live_llm,
                    "cache_hit": llm_result.cache_hit,
                    "input_tokens": llm_result.input_tokens,
                    "output_tokens": llm_result.output_tokens,
                    "total_tokens": llm_result.total_tokens,
                    "latency_sec": llm_result.latency_sec,
                    "attempts": llm_result.attempts,
                    "error": llm_result.error,
                }
            )

        trace = CaseTrace(
            case_id=request.case_id,
            request_input=request.model_dump(mode="json"),
            retrieved_evidence=_build_evidence_trace_summary(evidence),
            calculated_metrics=[p.model_dump(mode="json") for p in placements],
            constraint_results=[c.model_dump(mode="json") for c in constraints],
            comparisons=[c.model_dump(mode="json") for c in comparisons],
            creative_findings=creative_findings,
            experiment_findings=[exp.model_dump(mode="json") for exp in completed_experiments],
            llm_calls=llm_call_trace,
            optimizer_candidates=[c.model_dump(mode="json") for c in opt_result.candidates],
            optimizer_allocations=[a.model_dump(mode="json") for a in opt_result.allocations],
            final_plan=case_output.model_dump(mode="json"),
            validation_errors=validation.errors,
            validation_warnings=validation.warnings,
            duration_sec=round(time.perf_counter() - start_time, 4),
        )
        self.trace_logger.save_trace(trace)

        return case_output

    def run_batch(self, requests: Sequence[MarketingRequest]) -> BatchRunResult:
        """Run a batch of requests with per-request error isolation."""
        outputs: list[CaseOutput] = []
        failed_cases: dict[str, str] = {}

        for req in requests:
            try:
                out = self.run_case(req)
                outputs.append(out)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                logger.exception("Error processing case %s: %s", req.case_id, err_msg)
                failed_cases[req.case_id] = err_msg
                try:
                    self.trace_logger.save_trace(
                        CaseTrace(
                            case_id=req.case_id,
                            request_input=req.model_dump(mode="json"),
                            error=err_msg,
                            validation_errors=[err_msg],
                        )
                    )
                except Exception:
                    logger.exception("Failed to write error trace for %s", req.case_id)

        return BatchRunResult(
            outputs=outputs,
            failed_cases=failed_cases,
            total_requests=len(requests),
            succeeded_count=len(outputs),
            failed_count=len(failed_cases),
        )
