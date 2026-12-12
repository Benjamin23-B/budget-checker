"""Deterministic delivery, outcome, and secondary metric aggregation.

Aggregates deliveries per ``(ad_id, scope_id)`` up to ``as_of`` without
joining ``outcome_reports`` and ``secondary_reports`` together, preventing
row duplication. Never treats missing or pending values as ``0`` and never
rounds intermediate calculations.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Literal, Optional, Sequence

from pydantic import BaseModel

from code.schemas import (
    DecisionMetricItem,
    DeliveryRecord,
    MetricStatus,
    OutcomeReport,
    PrimaryMetricReport,
    ScopeRef,
    SecondaryMetricReport,
    SecondaryReport,
)


class PlacementMetrics(BaseModel):
    """Aggregated deterministic metrics for one ``(ad_id, scope_id)`` placement."""

    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    impressions: int
    clicks: int
    interactions: int
    video_starts: Optional[int] = None
    spend_usd: float
    ctr: Optional[float] = None
    cpc_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    outcome_status: MetricStatus
    outcome_settles_on: Optional[date] = None
    outcome_report_ids: list[str]
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_value_pct: Optional[float] = None
    secondary_status: MetricStatus
    secondary_settles_on: Optional[date] = None
    secondary_report_ids: list[str]


def _select_authoritative_outcome(
    reports: Sequence[OutcomeReport],
) -> OutcomeReport:
    """Pick the authoritative outcome report for a single delivery.

    Prefers non-operational-dashboard reports (e.g. signed reconciliations)
    when available, and takes the latest report by ``(reported_on, report_id)``.
    """
    non_operational = [
        r
        for r in reports
        if "operational dashboard export" not in (r.measurement_definition or "").lower()
    ]
    candidates = non_operational if non_operational else list(reports)
    return max(candidates, key=lambda r: (r.reported_on, r.report_id))


def _select_authoritative_secondary(
    reports: Sequence[SecondaryReport],
) -> SecondaryReport:
    """Pick the latest secondary report for a single delivery."""
    return max(reports, key=lambda r: (r.reported_on, r.report_id))


def _aggregate_outcomes_for_deliveries(
    delivery_ids: Sequence[str],
    outcome_reports: Sequence[OutcomeReport],
    success_event: str,
    as_of: date,
) -> tuple[Optional[int], MetricStatus, Optional[date], list[str]]:
    """Aggregate outcome counts and status for a placement's deliveries."""
    by_delivery: dict[str, list[OutcomeReport]] = defaultdict(list)
    for report in outcome_reports:
        if (
            report.delivery_id in delivery_ids
            and report.reported_on <= as_of
            and report.event == success_event
            and report.stage == "outcome"
        ):
            by_delivery[report.delivery_id].append(report)

    selected: list[OutcomeReport] = []
    missing_delivery = False
    for did in delivery_ids:
        if did in by_delivery:
            selected.append(_select_authoritative_outcome(by_delivery[did]))
        else:
            missing_delivery = True

    if not selected:
        return None, "unavailable", None, []

    report_ids = [r.report_id for r in selected]
    settled = [r for r in selected if r.count is not None]
    pending = [r for r in selected if r.count is None and r.settles_on is not None]
    unsettled_no_date = [r for r in selected if r.count is None and r.settles_on is None]

    settles_dates = [r.settles_on for r in pending if r.settles_on is not None]
    latest_settles = max(settles_dates) if settles_dates else None

    if len(settled) == len(selected) and not missing_delivery:
        total_outcomes = sum(r.count for r in settled if r.count is not None)
        return total_outcomes, "confirmed", None, report_ids

    if settled and (pending or unsettled_no_date or missing_delivery):
        return None, "partial_window", latest_settles, report_ids

    if pending and not settled:
        return None, "pending", latest_settles, report_ids

    return None, "unavailable", None, report_ids


def _aggregate_secondary_for_deliveries(
    delivery_ids: Sequence[str],
    secondary_reports: Sequence[SecondaryReport],
    secondary_metric: str,
    as_of: date,
) -> tuple[Optional[int], Optional[int], Optional[float], MetricStatus, Optional[date], list[str]]:
    """Aggregate secondary metric numerator, denominator, percentage, and status."""
    by_delivery: dict[str, list[SecondaryReport]] = defaultdict(list)
    for report in secondary_reports:
        if (
            report.delivery_id in delivery_ids
            and report.reported_on <= as_of
            and report.metric == secondary_metric
        ):
            by_delivery[report.delivery_id].append(report)

    selected: list[SecondaryReport] = []
    missing_delivery = False
    for did in delivery_ids:
        if did in by_delivery:
            selected.append(_select_authoritative_secondary(by_delivery[did]))
        else:
            missing_delivery = True

    if not selected:
        return None, None, None, "unavailable", None, []

    report_ids = [r.report_id for r in selected]
    settled = [r for r in selected if r.numerator is not None]
    pending = [r for r in selected if r.numerator is None and r.settles_on is not None]
    unsettled_no_date = [r for r in selected if r.numerator is None and r.settles_on is None]

    settles_dates = [r.settles_on for r in pending if r.settles_on is not None]
    latest_settles = max(settles_dates) if settles_dates else None

    if len(settled) == len(selected) and not missing_delivery:
        total_num = sum(r.numerator for r in settled if r.numerator is not None)
        total_den = sum(r.denominator for r in settled)
        if total_den <= 0:
            return total_num, total_den, None, "unavailable", None, report_ids
        pct = (total_num / total_den) * 100.0
        return total_num, total_den, pct, "confirmed", None, report_ids

    if settled and (pending or unsettled_no_date or missing_delivery):
        return None, None, None, "partial_window", latest_settles, report_ids

    if pending and not settled:
        return None, None, None, "pending", latest_settles, report_ids

    return None, None, None, "unavailable", None, report_ids


def evaluate_secondary_limit(
    value_pct: Optional[float],
    status: MetricStatus,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> Optional[bool]:
    """Evaluate whether a secondary metric passes its limit.

    Returns ``None`` if status is not ``confirmed`` or ``value_pct`` is ``None``.
    """
    if status != "confirmed" or value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct
    if operator == ">=":
        return value_pct >= limit_pct
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def aggregate_placement_metrics(
    deliveries: Sequence[DeliveryRecord],
    outcome_reports: Sequence[OutcomeReport],
    secondary_reports: Sequence[SecondaryReport],
    success_event: str,
    secondary_metric: str,
    as_of: date,
) -> list[PlacementMetrics]:
    """Aggregate deliveries per ``(ad_id, scope_id)`` up to ``as_of``.

    Keeps outcome and secondary aggregations completely separate so rows are
    never multiplied.
    """
    grouped: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
    for delivery in deliveries:
        if delivery.delivery_date <= as_of:
            grouped[(delivery.ad_id, delivery.scope_id)].append(delivery)

    results: list[PlacementMetrics] = []
    for (ad_id, scope_id), group_deliveries in grouped.items():
        group_deliveries.sort(key=lambda d: (d.delivery_date, d.delivery_id))
        delivery_ids = [d.delivery_id for d in group_deliveries]

        impressions = sum(d.impressions for d in group_deliveries)
        clicks = sum(d.clicks for d in group_deliveries)
        interactions = sum(d.interactions for d in group_deliveries)
        spend_usd = sum(d.spend_usd for d in group_deliveries)

        video_vals = [d.video_starts for d in group_deliveries if d.video_starts is not None]
        video_starts = sum(video_vals) if video_vals else None

        ctr = (clicks / impressions) if impressions > 0 else None
        cpc_usd = (spend_usd / clicks) if clicks > 0 else None

        outcomes, outcome_status, outcome_settles, outcome_rids = (
            _aggregate_outcomes_for_deliveries(
                delivery_ids=delivery_ids,
                outcome_reports=outcome_reports,
                success_event=success_event,
                as_of=as_of,
            )
        )

        sec_num, sec_den, sec_pct, sec_status, sec_settles, sec_rids = (
            _aggregate_secondary_for_deliveries(
                delivery_ids=delivery_ids,
                secondary_reports=secondary_reports,
                secondary_metric=secondary_metric,
                as_of=as_of,
            )
        )

        results.append(
            PlacementMetrics(
                ad_id=ad_id,
                scope_id=scope_id,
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
        )

    return results


def build_decision_metric_item(
    placement: PlacementMetrics,
    primary: PrimaryMetricReport,
    secondary_metric: str,
    secondary_operator: Literal["<=", ">="],
    secondary_limit_pct: float,
    round_digits: Optional[int] = 2,
) -> DecisionMetricItem:
    """Construct a schema-valid ``DecisionMetricItem`` from placement metrics."""
    sec_value = placement.secondary_value_pct
    if sec_value is not None and round_digits is not None:
        sec_value = round(sec_value, round_digits)

    meets_limit = evaluate_secondary_limit(
        value_pct=placement.secondary_value_pct,
        status=placement.secondary_status,
        operator=secondary_operator,
        limit_pct=secondary_limit_pct,
    )

    secondary = SecondaryMetricReport(
        name=secondary_metric,
        value=sec_value,
        unit="percent",
        status=placement.secondary_status,
        operator=secondary_operator,
        limit=secondary_limit_pct,
        meets_limit=meets_limit,
    )

    return DecisionMetricItem(
        ad_variant_id=placement.ad_id,
        scope=ScopeRef(scope_id=placement.scope_id),
        primary=primary,
        secondary=secondary,
    )
