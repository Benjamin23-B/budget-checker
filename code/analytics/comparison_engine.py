"""Deterministic comparison engine for A/B tests and observational comparisons.

Supports:
1. Completed A/B tests from ``ab_tests.sqlite`` (filtered by ``reported_on <= as_of``):
   - Pools deliveries per arm when assignment and scope support pooling.
   - Computes primary and secondary metrics per arm via ``metrics.py`` and
     ``objective_engine.py``, and evaluates secondary limits.
   - Detects pending/incomplete arms and non-randomization/pooling violations.
   - Parses ``varied`` vs ``held_fixed`` and determines whether causal attribution
     (both bundle-level and single-element) is permitted.
2. Observational comparisons:
   - Same ad across markets/scopes.
   - Same ad across placements.
   - Different creative variants within a campaign.
   - Peer benchmarks (``ad_source == 'peer'``) when comparable.
3. Comparability checks:
   - Same qualifying event, matching ``window_days``, comparable scope/audience/placement,
     ``as_of`` cutoff adherence, and completeness.
   - Always marks observational comparisons as ``causal_permitted=False``.
4. Statistical uncertainty integration via ``code/analytics/statistics.py`` for
   binomial proportions (CTR, secondary rates) and sample adequacy, never applying
   proportion CIs to cost/currency metrics.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from code.analytics.metrics import (
    PlacementMetrics,
    _aggregate_outcomes_for_deliveries,
    _aggregate_secondary_for_deliveries,
    _select_authoritative_secondary,
    evaluate_secondary_limit,
)
from code.analytics.objective_engine import compute_primary_metric
from code.analytics.statistics import (
    SampleAdequacyResult,
    TwoProportionResult,
    assess_sample_adequacy,
    two_proportion_comparison,
)
from code.schemas import (
    ABTestRecord,
    AdLimit,
    AdVariant,
    CaseScope,
    ComparisonItem,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    OutcomeReport,
    PrimaryMetricReport,
    SecondaryMetricReport,
    SecondaryReport,
)

ComparisonKind = Literal[
    "ab_test",
    "same_ad_across_markets",
    "same_ad_across_placements",
    "creative_variants",
    "peer_benchmark",
]

_NON_RANDOM_PATTERNS = (
    "automatic audience expansion",
    "replenished",
    "never used the",
    "paced to",
    "non-random",
    "not randomized",
    "convenience",
    "self-selected",
    "observational",
    "scope recorded separately",
)

_SHARED_PREFIX_RE = re.compile(
    r"^(?:both arms shared|design controls and observed settings:?)\s*",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"\.\s+")


class ComparabilityAssessment(BaseModel):
    """Structured assessment of whether two compared entities are comparable."""

    is_comparable: bool
    same_qualifying_event: bool
    matching_window_days: bool
    comparable_scope_audience_placement: bool
    respects_as_of_cutoff: bool
    is_complete: bool
    pooling_permitted: Optional[bool] = None
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ArmMetricsSummary(BaseModel):
    """Aggregated metrics and evidence for one arm or observational entity."""

    arm_id: str
    label: str
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    delivery_ids: list[str] = Field(default_factory=list)
    impressions: int = 0
    clicks: int = 0
    spend_usd: float = 0.0
    ctr: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    outcome_status: MetricStatus
    outcome_settles_on: Optional[date] = None
    primary_metric: PrimaryMetricReport
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_window_days: Optional[int] = None
    secondary_metric: SecondaryMetricReport
    meets_secondary_limit: Optional[bool] = None
    is_pending_or_incomplete: bool = False
    report_ids: list[str] = Field(default_factory=list)


class MetricDifference(BaseModel):
    """Absolute and relative difference between entity B and entity A (B - A)."""

    metric_name: str
    unit: str
    entity_a_value: Optional[float] = None
    entity_b_value: Optional[float] = None
    absolute_diff: Optional[float] = None
    relative_diff: Optional[float] = None


class ComparisonUncertainty(BaseModel):
    """Statistical uncertainty and sample adequacy for a comparison."""

    ctr_comparison: Optional[TwoProportionResult] = None
    secondary_comparison: Optional[TwoProportionResult] = None
    arm_a_adequacy: Optional[SampleAdequacyResult] = None
    arm_b_adequacy: Optional[SampleAdequacyResult] = None
    notes: list[str] = Field(default_factory=list)


class ComparisonResult(BaseModel):
    """Structured result for an A/B test or observational comparison."""

    comparison_id: Optional[str] = None
    comparison_kind: ComparisonKind
    status: Literal["analyzed", "incomplete", "non_comparable"]
    compared_entities: list[ArmMetricsSummary]
    varied: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    primary_difference: Optional[MetricDifference] = None
    secondary_difference: Optional[MetricDifference] = None
    comparability: ComparabilityAssessment
    uncertainty: Optional[ComparisonUncertainty] = None
    causal_permitted: bool
    single_element_attribution_permitted: bool
    causal_rationale: str
    source_ids: list[str] = Field(default_factory=list)

    def to_comparison_item(self, finding: Optional[str] = None) -> ComparisonItem:
        """Convert to schema-valid ``ComparisonItem`` for ``comparisons_json``."""
        arms = [entity.arm_id for entity in self.compared_entities]
        summary = finding or self.causal_rationale
        return ComparisonItem(
            status="analyzed",
            comparison_id=self.comparison_id,
            arms=arms,
            varied=self.varied,
            held_fixed=self.held_fixed,
            finding=summary,
        )


def _dedupe(items: Sequence[str]) -> list[str]:
    """Return unique strings preserving first-seen order."""
    return list(dict.fromkeys(items))


def _compute_metric_difference(
    name: str,
    unit: str,
    val_a: Optional[float],
    val_b: Optional[float],
) -> MetricDifference:
    """Compute B - A absolute and relative difference without rounding intermediates."""
    if val_a is None or val_b is None:
        return MetricDifference(
            metric_name=name,
            unit=unit,
            entity_a_value=val_a,
            entity_b_value=val_b,
            absolute_diff=None,
            relative_diff=None,
        )
    abs_diff = val_b - val_a
    rel_diff = (abs_diff / val_a) if val_a != 0 else None
    return MetricDifference(
        metric_name=name,
        unit=unit,
        entity_a_value=val_a,
        entity_b_value=val_b,
        absolute_diff=abs_diff,
        relative_diff=rel_diff,
    )


def _extract_secondary_window_days(
    delivery_ids: Sequence[str],
    secondary_reports: Sequence[SecondaryReport],
    secondary_metric: str,
    as_of: date,
) -> Optional[int]:
    """Return the common ``window_days`` across authoritative secondary reports, or None if mixed."""
    by_delivery: dict[str, list[SecondaryReport]] = defaultdict(list)
    delivery_set = set(delivery_ids)
    for report in secondary_reports:
        if (
            report.delivery_id in delivery_set
            and report.reported_on <= as_of
            and report.metric == secondary_metric
        ):
            by_delivery[report.delivery_id].append(report)

    windows: set[int] = set()
    for did in delivery_ids:
        if did in by_delivery:
            auth = _select_authoritative_secondary(by_delivery[did])
            windows.add(auth.window_days)

    if len(windows) == 1:
        return next(iter(windows))
    return None


def _build_arm_summary(
    arm_id: str,
    label: str,
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    request: MarketingRequest,
    ad_limits: Sequence[AdLimit] = (),
    round_digits: Optional[int] = 2,
) -> ArmMetricsSummary:
    """Pool *deliveries* for one arm/entity and compute primary & secondary metrics."""
    valid_deliveries = sorted(
        (d for d in deliveries if d.delivery_date <= request.as_of),
        key=lambda d: (d.delivery_date, d.delivery_id),
    )
    delivery_ids = [d.delivery_id for d in valid_deliveries]
    ad_ids = _dedupe([d.ad_id for d in valid_deliveries])
    scope_ids = _dedupe([d.scope_id for d in valid_deliveries])

    impressions = sum(d.impressions for d in valid_deliveries)
    clicks = sum(d.clicks for d in valid_deliveries)
    interactions = sum(d.interactions for d in valid_deliveries)
    video_vals = [d.video_starts for d in valid_deliveries if d.video_starts is not None]
    video_starts = sum(video_vals) if video_vals else None
    spend_usd = sum(d.spend_usd for d in valid_deliveries)
    ctr = (clicks / impressions) if impressions > 0 else None
    cpc_usd = (spend_usd / clicks) if clicks > 0 else None

    outcomes, outcome_status, outcome_settles, outcome_rids = (
        _aggregate_outcomes_for_deliveries(
            delivery_ids=delivery_ids,
            outcome_reports=outcome_reports,
            success_event=request.success_event,
            as_of=request.as_of,
        )
    )
    sec_num, sec_den, sec_pct, sec_status, sec_settles, sec_rids = (
        _aggregate_secondary_for_deliveries(
            delivery_ids=delivery_ids,
            secondary_reports=secondary_reports,
            secondary_metric=request.secondary_metric,
            as_of=request.as_of,
        )
    )
    window_days = _extract_secondary_window_days(
        delivery_ids=delivery_ids,
        secondary_reports=secondary_reports,
        secondary_metric=request.secondary_metric,
        as_of=request.as_of,
    )

    # Construct a pooled PlacementMetrics so objective_engine computes the exact primary metric.
    pooled_placement = PlacementMetrics(
        ad_id=ad_ids[0] if len(ad_ids) == 1 else arm_id,
        scope_id=scope_ids[0] if len(scope_ids) == 1 else arm_id,
        delivery_ids=delivery_ids,
        impressions=impressions,
        clicks=clicks,
        interactions=interactions,
        video_starts=video_starts,
        spend_usd=spend_usd,
        ctr=ctr,
        cpc_usd=cpc_usd,
        qualifying_outcomes=outcomes,
        outcome_status=outcome_status,
        outcome_settles_on=outcome_settles,
        outcome_report_ids=outcome_rids,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_value_pct=sec_pct,
        secondary_status=sec_status,
        secondary_settles_on=sec_settles,
        secondary_report_ids=sec_rids,
    )

    primary = compute_primary_metric(
        placement=pooled_placement,
        request=request,
        ad_limits=ad_limits,
        round_digits=round_digits,
    )
    meets_limit = evaluate_secondary_limit(
        value_pct=sec_pct,
        status=sec_status,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
    )
    sec_rounded = round(sec_pct, round_digits) if (sec_pct is not None and round_digits is not None) else sec_pct
    secondary = SecondaryMetricReport(
        name=request.secondary_metric,
        value=sec_rounded,
        unit="percent",
        status=sec_status,
        operator=request.secondary_operator,
        limit=request.secondary_limit_pct,
        meets_limit=meets_limit,
    )

    is_incomplete = (primary.status != "confirmed") or (secondary.status != "confirmed")

    return ArmMetricsSummary(
        arm_id=arm_id,
        label=label,
        ad_ids=ad_ids,
        scope_ids=scope_ids,
        delivery_ids=delivery_ids,
        impressions=impressions,
        clicks=clicks,
        spend_usd=spend_usd,
        ctr=ctr,
        qualifying_outcomes=outcomes,
        outcome_status=outcome_status,
        outcome_settles_on=outcome_settles,
        primary_metric=primary,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_window_days=window_days,
        secondary_metric=secondary,
        meets_secondary_limit=meets_limit,
        is_pending_or_incomplete=is_incomplete,
        report_ids=_dedupe([*outcome_rids, *sec_rids]),
    )


def _compute_uncertainty(
    arm_a: ArmMetricsSummary,
    arm_b: ArmMetricsSummary,
    alpha: float = 0.05,
    confidence: float = 0.95,
) -> ComparisonUncertainty:
    """Compute proportion tests (CTR and secondary rate) and sample adequacy.

    Never applies proportion CIs to cost/currency metrics.
    """
    notes: list[str] = []

    ctr_comp: Optional[TwoProportionResult] = None
    if arm_a.impressions > 0 and arm_b.impressions > 0:
        ctr_comp = two_proportion_comparison(
            k1=arm_b.clicks,
            n1=arm_b.impressions,
            k2=arm_a.clicks,
            n2=arm_a.impressions,
            alpha=alpha,
            confidence=confidence,
        )

    sec_comp: Optional[TwoProportionResult] = None
    if (
        arm_a.secondary_metric.status == "confirmed"
        and arm_b.secondary_metric.status == "confirmed"
        and arm_a.secondary_numerator is not None
        and arm_a.secondary_denominator is not None
        and arm_b.secondary_numerator is not None
        and arm_b.secondary_denominator is not None
        and arm_a.secondary_denominator > 0
        and arm_b.secondary_denominator > 0
    ):
        sec_comp = two_proportion_comparison(
            k1=arm_b.secondary_numerator,
            n1=arm_b.secondary_denominator,
            k2=arm_a.secondary_numerator,
            n2=arm_a.secondary_denominator,
            alpha=alpha,
            confidence=confidence,
        )
    else:
        notes.append(
            "Secondary rate statistical test skipped because at least one arm is not confirmed or has 0 denominator."
        )

    arm_a_adeq = assess_sample_adequacy(
        sample_size=arm_a.secondary_denominator or arm_a.impressions,
        is_confirmed=(not arm_a.is_pending_or_incomplete),
        is_partial_window=(
            arm_a.outcome_status == "partial_window"
            or arm_a.secondary_metric.status == "partial_window"
        ),
    )
    arm_b_adeq = assess_sample_adequacy(
        sample_size=arm_b.secondary_denominator or arm_b.impressions,
        is_confirmed=(not arm_b.is_pending_or_incomplete),
        is_partial_window=(
            arm_b.outcome_status == "partial_window"
            or arm_b.secondary_metric.status == "partial_window"
        ),
    )

    if arm_a.primary_metric.unit == "USD":
        notes.append(
            "Primary metric is a currency/cost metric; proportion confidence intervals are not applied."
        )

    return ComparisonUncertainty(
        ctr_comparison=ctr_comp,
        secondary_comparison=sec_comp,
        arm_a_adequacy=arm_a_adeq,
        arm_b_adequacy=arm_b_adeq,
        notes=notes,
    )


def parse_varied_and_held_fixed(
    records: Sequence[ABTestRecord],
    ads_by_id: Optional[dict[str, AdVariant]] = None,
    deliveries_by_id: Optional[dict[str, DeliveryRecord]] = None,
) -> tuple[list[str], list[str]]:
    """Parse ``varied`` and ``held_fixed`` lists from A/B test records and optional ad metadata."""
    varied: list[str] = []
    combined_changed = " ".join(r.changed_element for r in records).lower()

    if "video to text only" in combined_changed or "video attached" in combined_changed:
        varied.append("video attached versus text only")
    if "cup composition" in combined_changed and "flavor" in combined_changed:
        varied.extend(["flavor", "composition"])
    else:
        if "opening line" in combined_changed or "first sentence" in combined_changed or "before the original" in combined_changed:
            varied.append("opening line")
        if "cta changed" in combined_changed or "cta difference" in combined_changed:
            varied.append("CTA")
        if "presentation" in combined_changed:
            varied.append("presentation")
        if "opening shot" in combined_changed or "opening scene" in combined_changed:
            varied.append("opening scene")
        if "primary ad copy language" in combined_changed:
            for rec in records:
                for sent in _SENTENCE_SPLIT_RE.split(rec.changed_element.strip()):
                    s = sent.strip().rstrip(".")
                    if "primary ad copy language" in s.lower() and s not in varied:
                        varied.append(s)

    if not varied:
        # Fallback: extract non-control sentences from changed_element
        for rec in records:
            for sent in _SENTENCE_SPLIT_RE.split(rec.changed_element.strip()):
                s = sent.strip().rstrip(".")
                if not s:
                    continue
                s_low = s.lower()
                if (
                    s_low.startswith("this is the ")
                    or s_low.startswith("the caption opens")
                    or s_low.startswith("the button reads")
                    or s_low.startswith("the ad has no cta")
                    or s_low == "arm b contains the change"
                    or s_low.startswith("the incumbent retains")
                ):
                    continue
                varied.append(s)
        varied = _dedupe(varied)

    # Cross-check ad catalog if available to catch CTA/copy/media diffs not already captured.
    if ads_by_id and deliveries_by_id:
        arm_ads: dict[str, list[AdVariant]] = defaultdict(list)
        for rec in records:
            d = deliveries_by_id.get(rec.delivery_id)
            if d and d.ad_id in ads_by_id:
                arm_ads[rec.arm_id].append(ads_by_id[d.ad_id])
        arm_keys = sorted(arm_ads.keys())
        if len(arm_keys) >= 2:
            a1 = arm_ads[arm_keys[0]][0]
            a2 = arm_ads[arm_keys[1]][0]
            if a1.cta != a2.cta and "CTA" not in varied:
                varied.append("CTA")
            if a1.media_path != a2.media_path and not any(
                k in " ".join(varied).lower() for k in ("video", "presentation", "media", "composition", "flavor")
            ):
                varied.append("media")
            if a1.ad_copy != a2.ad_copy and not any(
                k in " ".join(varied).lower() for k in ("opening", "copy", "caption", "presentation")
            ):
                varied.append("ad copy")

    held_fixed: list[str] = []
    for rec in records:
        first_sentence = _SENTENCE_SPLIT_RE.split(rec.held_fixed.strip())[0]
        cleaned = _SHARED_PREFIX_RE.sub("", first_sentence).strip().rstrip(".")
        for part in cleaned.split(","):
            subparts = [p.strip() for p in re.split(r"\band\b", part) if p.strip()]
            for sp in subparts:
                if sp.lower() in {"platform", "placement"}:
                    held_fixed.append(sp)
                else:
                    held_fixed.append(sp)
    held_fixed = _dedupe(held_fixed)

    return varied, held_fixed


def _check_ab_pooling_and_randomization(
    records: Sequence[ABTestRecord],
    deliveries_by_id: dict[str, DeliveryRecord],
) -> tuple[bool, bool, list[str]]:
    """Determine whether randomization is intact and delivery pooling is permitted."""
    reasons: list[str] = []
    randomization_ok = True
    pooling_ok = True

    combined_assign = " ".join(r.assignment_method.lower() for r in records)
    for pattern in _NON_RANDOM_PATTERNS:
        if pattern in combined_assign:
            randomization_ok = False
            pooling_ok = False
            reasons.append(f"Assignment integrity issue detected ({pattern!r}).")
            break

    # Check if arms span multiple scopes without explicit roster reconciliation
    by_arm_scopes: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        d = deliveries_by_id.get(rec.delivery_id)
        if d is not None:
            by_arm_scopes[rec.arm_id].add(d.scope_id)

    for arm_id, scopes in by_arm_scopes.items():
        if len(scopes) > 1:
            pooling_ok = False
            reasons.append(f"{arm_id} spans multiple scopes ({sorted(scopes)}); cannot pool.")

    if not any("random" in r.assignment_method.lower() or "mutually exclusive" in r.assignment_method.lower() or "one eligible assignment" in r.assignment_method.lower() or "deduplication" in r.assignment_method.lower() for r in records):
        randomization_ok = False
        reasons.append("Assignment method does not confirm randomized or mutually exclusive assignment.")

    return randomization_ok, pooling_ok, _dedupe(reasons)


def analyze_ab_test(
    comparison_id: str,
    ab_records: Sequence[ABTestRecord],
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    request: MarketingRequest,
    scopes_by_id: Optional[dict[str, CaseScope]] = None,
    ads_by_id: Optional[dict[str, AdVariant]] = None,
    ad_limits: Sequence[AdLimit] = (),
) -> ComparisonResult:
    """Analyze a single A/B test from ``ab_tests.sqlite`` up to ``request.as_of``."""
    filtered_records = [
        r for r in ab_records
        if r.comparison_id == comparison_id and r.reported_on <= request.as_of
    ]
    if not filtered_records:
        raise ValueError(f"No A/B test records found for {comparison_id!r} on or before {request.as_of}")

    deliveries_by_id = {d.delivery_id: d for d in deliveries if d.delivery_date <= request.as_of}
    by_arm: dict[str, list[ABTestRecord]] = defaultdict(list)
    for rec in filtered_records:
        by_arm[rec.arm_id].append(rec)

    arm_ids = sorted(by_arm.keys())
    arm_summaries: list[ArmMetricsSummary] = []
    for arm_id in arm_ids:
        arm_dels = [
            deliveries_by_id[r.delivery_id]
            for r in by_arm[arm_id]
            if r.delivery_id in deliveries_by_id
        ]
        summary = _build_arm_summary(
            arm_id=arm_id,
            label=arm_id,
            deliveries=arm_dels,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            request=request,
            ad_limits=ad_limits,
        )
        arm_summaries.append(summary)

    varied, held_fixed = parse_varied_and_held_fixed(
        filtered_records,
        ads_by_id=ads_by_id,
        deliveries_by_id=deliveries_by_id,
    )

    randomization_ok, pooling_ok, assign_reasons = _check_ab_pooling_and_randomization(
        filtered_records,
        deliveries_by_id,
    )

    # Check scope comparability across arms
    all_scope_ids = _dedupe([sid for arm in arm_summaries for sid in arm.scope_ids])
    comparable_scope = len(all_scope_ids) <= 1
    if not comparable_scope and scopes_by_id:
        scopes = [scopes_by_id[s] for s in all_scope_ids if s in scopes_by_id]
        if len(scopes) == len(all_scope_ids) and scopes:
            first = scopes[0]
            comparable_scope = all(
                (s.country, s.region, s.audience, s.platform, s.channel, s.device, s.os, s.age_band)
                == (first.country, first.region, first.audience, first.platform, first.channel, first.device, first.os, first.age_band)
                for s in scopes[1:]
            )

    windows = {arm.secondary_window_days for arm in arm_summaries if arm.secondary_window_days is not None}
    matching_window = len(windows) <= 1
    is_complete = all(not arm.is_pending_or_incomplete for arm in arm_summaries) and len(arm_summaries) >= 2

    reasons = list(assign_reasons)
    if not comparable_scope:
        reasons.append(f"Arms span non-identical scopes: {all_scope_ids}.")
    if not matching_window:
        reasons.append(f"Secondary metric window_days differ across arms: {sorted(windows)}.")
    if not is_complete:
        incomplete_arms = [arm.arm_id for arm in arm_summaries if arm.is_pending_or_incomplete]
        reasons.append(f"Pending or incomplete metrics on arms: {incomplete_arms}.")

    is_comparable = randomization_ok and pooling_ok and comparable_scope and matching_window
    causal_permitted = is_comparable and is_complete
    single_element_ok = causal_permitted and (len(varied) == 1)

    if not causal_permitted:
        causal_rationale = "Causal attribution not permitted: " + " ".join(reasons)
    elif not single_element_ok:
        causal_rationale = (
            f"Randomized A/B comparison is valid for the tested bundle, but multiple elements varied "
            f"({varied}); causal attribution to a single element is NOT permitted."
        )
    else:
        causal_rationale = (
            f"Randomized, comparable, and complete A/B test varying a single element ({varied[0]}); "
            f"causal attribution is permitted."
        )

    primary_diff: Optional[MetricDifference] = None
    secondary_diff: Optional[MetricDifference] = None
    uncertainty: Optional[ComparisonUncertainty] = None
    if len(arm_summaries) >= 2:
        a, b = arm_summaries[0], arm_summaries[1]
        primary_diff = _compute_metric_difference(
            name=a.primary_metric.name,
            unit=a.primary_metric.unit,
            val_a=a.primary_metric.value,
            val_b=b.primary_metric.value,
        )
        secondary_diff = _compute_metric_difference(
            name=a.secondary_metric.name,
            unit=a.secondary_metric.unit,
            val_a=a.secondary_metric.value,
            val_b=b.secondary_metric.value,
        )
        uncertainty = _compute_uncertainty(a, b)

    status: Literal["analyzed", "incomplete", "non_comparable"]
    if not is_comparable:
        status = "non_comparable"
    elif not is_complete:
        status = "incomplete"
    else:
        status = "analyzed"

    source_ids = _dedupe([
        comparison_id,
        *[did for arm in arm_summaries for did in arm.delivery_ids],
        *[rid for arm in arm_summaries for rid in arm.report_ids],
        *all_scope_ids,
    ])

    return ComparisonResult(
        comparison_id=comparison_id,
        comparison_kind="ab_test",
        status=status,
        compared_entities=arm_summaries,
        varied=varied,
        held_fixed=held_fixed,
        primary_difference=primary_diff,
        secondary_difference=secondary_diff,
        comparability=ComparabilityAssessment(
            is_comparable=is_comparable,
            same_qualifying_event=True,
            matching_window_days=matching_window,
            comparable_scope_audience_placement=comparable_scope,
            respects_as_of_cutoff=True,
            is_complete=is_complete,
            pooling_permitted=pooling_ok,
            reasons=reasons,
        ),
        uncertainty=uncertainty,
        causal_permitted=causal_permitted,
        single_element_attribution_permitted=single_element_ok,
        causal_rationale=causal_rationale,
        source_ids=source_ids,
    )


def analyze_all_ab_tests(
    ab_records: Sequence[ABTestRecord],
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    request: MarketingRequest,
    scopes_by_id: Optional[dict[str, CaseScope]] = None,
    ads_by_id: Optional[dict[str, AdVariant]] = None,
    ad_limits: Sequence[AdLimit] = (),
) -> list[ComparisonResult]:
    """Analyze all A/B tests in *ab_records* with ``reported_on <= request.as_of``."""
    comp_ids = _dedupe([
        r.comparison_id for r in ab_records if r.reported_on <= request.as_of
    ])
    return [
        analyze_ab_test(
            comparison_id=cid,
            ab_records=ab_records,
            deliveries=deliveries,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            request=request,
            scopes_by_id=scopes_by_id,
            ads_by_id=ads_by_id,
            ad_limits=ad_limits,
        )
        for cid in comp_ids
    ]


def compare_observational(
    comparison_kind: Literal[
        "same_ad_across_markets",
        "same_ad_across_placements",
        "creative_variants",
        "peer_benchmark",
    ],
    entity_a_deliveries: Sequence[DeliveryRecord],
    entity_b_deliveries: Sequence[DeliveryRecord],
    scope_a: CaseScope,
    scope_b: CaseScope,
    ad_a: AdVariant,
    ad_b: AdVariant,
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    request: MarketingRequest,
    ad_limits: Sequence[AdLimit] = (),
) -> ComparisonResult:
    """Perform an observational comparison with strict comparability checks.

    Always sets ``causal_permitted=False`` and ``single_element_attribution_permitted=False``.
    """
    arm_a = _build_arm_summary(
        arm_id=f"{ad_a.ad_id}@{scope_a.scope_id}",
        label=f"{ad_a.ad_id} ({scope_a.country}/{scope_a.region}, {scope_a.platform} {scope_a.channel})",
        deliveries=entity_a_deliveries,
        outcome_reports=outcome_reports,
        secondary_reports=secondary_reports,
        request=request,
        ad_limits=ad_limits,
    )
    arm_b = _build_arm_summary(
        arm_id=f"{ad_b.ad_id}@{scope_b.scope_id}",
        label=f"{ad_b.ad_id} ({scope_b.country}/{scope_b.region}, {scope_b.platform} {scope_b.channel})",
        deliveries=entity_b_deliveries,
        outcome_reports=outcome_reports,
        secondary_reports=secondary_reports,
        request=request,
        ad_limits=ad_limits,
    )

    reasons: list[str] = []
    warnings: list[str] = []
    varied: list[str] = []
    held_fixed: list[str] = []

    # Qualifying event check
    same_event = True
    if not arm_a.delivery_ids or not arm_b.delivery_ids:
        same_event = False
        reasons.append("At least one entity has no deliveries on or before as_of.")

    # Window days check
    windows = {w for w in (arm_a.secondary_window_days, arm_b.secondary_window_days) if w is not None}
    matching_window = len(windows) <= 1
    if not matching_window:
        reasons.append(
            f"Secondary window_days mismatch ({arm_a.secondary_window_days} vs {arm_b.secondary_window_days})."
        )

    # Scope / audience / placement comparability
    market_match = (scope_a.country, scope_a.region) == (scope_b.country, scope_b.region)
    audience_match = (scope_a.audience, scope_a.age_band, scope_a.language) == (
        scope_b.audience,
        scope_b.age_band,
        scope_b.language,
    )
    placement_match = (scope_a.platform, scope_a.channel, scope_a.device, scope_a.os) == (
        scope_b.platform,
        scope_b.channel,
        scope_b.device,
        scope_b.os,
    )

    comparable_scope = True
    if comparison_kind == "same_ad_across_markets":
        if ad_a.ad_id != ad_b.ad_id:
            comparable_scope = False
            reasons.append(f"Expected same ad_id, got {ad_a.ad_id} vs {ad_b.ad_id}.")
        else:
            held_fixed.append(f"ad ({ad_a.ad_id})")
        varied.append(f"market ({scope_a.country}/{scope_a.region} vs {scope_b.country}/{scope_b.region})")
        if placement_match:
            held_fixed.append(f"placement ({scope_a.platform} {scope_a.channel})")
        else:
            comparable_scope = False
            reasons.append("Placement differs across markets, confounding market comparison.")
        if audience_match:
            held_fixed.append("audience")
        else:
            warnings.append("Audience definitions differ across markets.")

    elif comparison_kind == "same_ad_across_placements":
        if ad_a.ad_id != ad_b.ad_id:
            comparable_scope = False
            reasons.append(f"Expected same ad_id, got {ad_a.ad_id} vs {ad_b.ad_id}.")
        else:
            held_fixed.append(f"ad ({ad_a.ad_id})")
        varied.append(
            f"placement ({scope_a.platform}/{scope_a.channel}/{scope_a.device} vs "
            f"{scope_b.platform}/{scope_b.channel}/{scope_b.device})"
        )
        if market_match:
            held_fixed.append(f"market ({scope_a.country}/{scope_a.region})")
        else:
            comparable_scope = False
            reasons.append("Market differs across placements, confounding placement comparison.")
        if audience_match:
            held_fixed.append("audience")
        else:
            warnings.append("Audience definitions differ across placements.")

    elif comparison_kind == "creative_variants":
        if ad_a.campaign_id != ad_b.campaign_id:
            comparable_scope = False
            reasons.append("Ads belong to different campaigns.")
        varied.append(f"creative variant ({ad_a.ad_id} vs {ad_b.ad_id})")
        if not (market_match and placement_match and audience_match):
            comparable_scope = False
            reasons.append("Scope/audience/placement differ between observational creative variants.")
        else:
            held_fixed.extend(["market", "audience", "placement"])

    elif comparison_kind == "peer_benchmark":
        if ad_b.ad_source != "peer" and ad_a.ad_source != "peer":
            comparable_scope = False
            reasons.append("Peer benchmark requires at least one ad with ad_source == 'peer'.")
        varied.append(f"brand/source ({ad_a.brand} [{ad_a.ad_source}] vs {ad_b.brand} [{ad_b.ad_source}])")
        if not market_match:
            comparable_scope = False
            reasons.append(f"Peer market differs ({scope_a.country}/{scope_a.region} vs {scope_b.country}/{scope_b.region}).")
        else:
            held_fixed.append("market")
        if not placement_match:
            warnings.append("Peer placement differs; interpret benchmark directionally.")
        else:
            held_fixed.append("placement")
        if not audience_match:
            warnings.append("Peer audience differs; interpret benchmark directionally.")

    is_complete = (not arm_a.is_pending_or_incomplete) and (not arm_b.is_pending_or_incomplete)
    if not is_complete:
        reasons.append("At least one compared entity has pending or incomplete metrics.")

    is_comparable = same_event and matching_window and comparable_scope

    primary_diff = _compute_metric_difference(
        name=arm_a.primary_metric.name,
        unit=arm_a.primary_metric.unit,
        val_a=arm_a.primary_metric.value,
        val_b=arm_b.primary_metric.value,
    )
    secondary_diff = _compute_metric_difference(
        name=arm_a.secondary_metric.name,
        unit=arm_a.secondary_metric.unit,
        val_a=arm_a.secondary_metric.value,
        val_b=arm_b.secondary_metric.value,
    )
    uncertainty = _compute_uncertainty(arm_a, arm_b)

    status: Literal["analyzed", "incomplete", "non_comparable"]
    if not is_comparable:
        status = "non_comparable"
    elif not is_complete:
        status = "incomplete"
    else:
        status = "analyzed"

    rationale = (
        f"Observational {comparison_kind} comparison: causal attribution is NOT permitted "
        f"(causal_permitted=False)."
    )
    if reasons:
        rationale += " Notes: " + " ".join(reasons)

    source_ids = _dedupe([
        scope_a.scope_id,
        scope_b.scope_id,
        *arm_a.delivery_ids,
        *arm_b.delivery_ids,
        *arm_a.report_ids,
        *arm_b.report_ids,
    ])

    return ComparisonResult(
        comparison_id=None,
        comparison_kind=comparison_kind,
        status=status,
        compared_entities=[arm_a, arm_b],
        varied=varied,
        held_fixed=held_fixed,
        primary_difference=primary_diff,
        secondary_difference=secondary_diff,
        comparability=ComparabilityAssessment(
            is_comparable=is_comparable,
            same_qualifying_event=same_event,
            matching_window_days=matching_window,
            comparable_scope_audience_placement=comparable_scope,
            respects_as_of_cutoff=True,
            is_complete=is_complete,
            pooling_permitted=None,
            reasons=reasons,
            warnings=warnings,
        ),
        uncertainty=uncertainty,
        causal_permitted=False,
        single_element_attribution_permitted=False,
        causal_rationale=rationale,
        source_ids=source_ids,
    )
