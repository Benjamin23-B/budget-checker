"""Tests for deterministic metrics aggregation and objective engine."""

from __future__ import annotations

import csv
import json
from datetime import date

import pytest

from code.analytics import (
    aggregate_placement_metrics,
    build_decision_metric_item,
    compute_net_value,
    compute_primary_metric,
    compute_projected_net_value,
    evaluate_secondary_limit,
    extract_per_ad_contributions,
    get_objective_spec,
)
from code.config import DATASET_DIR
from code.ingestion import load_marketing_requests, load_sample_marketing_requests
from code.repositories import (
    get_ad_limits,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import (
    AdLimit,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)


def test_objective_specs() -> None:
    cpo = get_objective_spec("cost_per_outcome")
    assert cpo.direction == "minimize"
    assert cpo.metric_name == "cost_per_outcome"
    assert cpo.unit == "USD"

    mco = get_objective_spec("max_confirmed_outcomes")
    assert mco.direction == "maximize"
    assert mco.metric_name == "max_confirmed_outcomes"
    assert mco.unit == "count"

    nv = get_objective_spec("net_value")
    assert nv.direction == "maximize"
    assert nv.metric_name == "net_value"
    assert nv.unit == "USD"


def test_all_sample_output_decision_metrics_match() -> None:
    reqs = {r.case_id: r for r in load_sample_marketing_requests()}
    with (DATASET_DIR / "sample_output.csv").open(encoding="utf-8") as f:
        outs = {r["case_id"]: r for r in csv.DictReader(f)}

    checked = 0
    for case_id, req in reqs.items():
        scopes = get_case_scopes(case_id)
        scope_ids = [s.scope_id for s in scopes]
        deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
        delivery_ids = [d.delivery_id for d in deliveries]
        outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
        secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)
        limits = get_ad_limits(scope_ids, req.as_of)

        placements = aggregate_placement_metrics(
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondary,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            as_of=req.as_of,
        )
        by_key = {(p.ad_id, p.scope_id): p for p in placements}

        for exp in json.loads(outs[case_id]["decision_metrics_json"]):
            key = (exp["ad_variant_id"], exp["scope"]["scope_id"])
            assert key in by_key
            placement = by_key[key]
            primary = compute_primary_metric(placement, req, limits)
            item = build_decision_metric_item(
                placement=placement,
                primary=primary,
                secondary_metric=req.secondary_metric,
                secondary_operator=req.secondary_operator,
                secondary_limit_pct=req.secondary_limit_pct,
            )
            checked += 1
            assert item.primary.name == exp["primary"]["name"]
            assert item.primary.unit == exp["primary"]["unit"]
            assert item.primary.status == exp["primary"]["status"]
            if exp["primary"]["value"] is None:
                assert item.primary.value is None
            else:
                assert item.primary.value == pytest.approx(exp["primary"]["value"], abs=0.011)

            assert item.secondary.status == exp["secondary"]["status"]
            assert item.secondary.meets_limit == exp["secondary"]["meets_limit"]
            if exp["secondary"]["value"] is None:
                assert item.secondary.value is None
            else:
                assert item.secondary.value == pytest.approx(exp["secondary"]["value"], abs=0.011)

    assert checked == 270


def test_case_36_per_ad_question_contributions() -> None:
    reqs = {r.case_id: r for r in load_marketing_requests()}
    req = reqs["case_36"]
    contribs = extract_per_ad_contributions(req.question)
    assert contribs == {"ad_09": 22.0, "ad_11": 25.0}

    scopes = get_case_scopes("case_36")
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
    secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)

    placements = aggregate_placement_metrics(
        deliveries, outcomes, secondary, req.success_event, req.secondary_metric, req.as_of
    )
    by_ad = {p.ad_id: p for p in placements}
    p_09 = compute_primary_metric(by_ad["ad_09"], req)
    p_11 = compute_primary_metric(by_ad["ad_11"], req)
    assert p_09.status == "confirmed"
    assert p_11.status == "confirmed"
    assert p_09.value == pytest.approx(
        by_ad["ad_09"].qualifying_outcomes * 22.0 - by_ad["ad_09"].spend_usd
    )
    assert p_11.value == pytest.approx(
        by_ad["ad_11"].qualifying_outcomes * 25.0 - by_ad["ad_11"].spend_usd
    )


def test_case_59_ad_limit_contributions_and_incentive() -> None:
    reqs = {r.case_id: r for r in load_marketing_requests()}
    req = reqs["case_59"]
    scopes = get_case_scopes("case_59")
    limits = get_ad_limits([s.scope_id for s in scopes], req.as_of)

    contribs = extract_per_ad_contributions(req.question, limits)
    # Must use approved $9.20 for ad_101 and $6.30 for ad_102, ignoring $11.45 unapproved revision
    assert contribs["ad_101"] == pytest.approx(9.20)
    assert contribs["ad_102"] == pytest.approx(6.30)

    net = compute_net_value(
        qualifying_outcomes=10,
        spend_usd=50.0,
        outcome_value_usd=contribs["ad_101"],
        incentive_cost_usd=req.incentive_cost_usd or 0.0,
    )
    assert net == pytest.approx(10 * (9.20 - 0.55) - 50.0)

    proj = compute_projected_net_value(
        reservation_price_usd=135.0,
        historical_spend_usd=67.5,
        historical_outcomes=10,
        unit_contribution_usd=9.20,
        incentive_cost_usd=0.55,
    )
    assert proj == pytest.approx(20 * (9.20 - 0.55) - 135.0)


def test_case_323_prefers_signed_reconciliation_over_operational_export() -> None:
    reqs = {r.case_id: r for r in load_marketing_requests()}
    req = reqs["case_323"]
    scopes = get_case_scopes("case_323")
    deliveries = get_deliveries_by_scopes([s.scope_id for s in scopes], req.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
    secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)

    placements = aggregate_placement_metrics(
        deliveries, outcomes, secondary, req.success_event, req.secondary_metric, req.as_of
    )
    by_delivery = {d_id: p for p in placements for d_id in p.delivery_ids}
    # delivery_1061 has signed reconciliation count=13 (2026-01-28) and operational export count=27 (2026-01-29)
    assert by_delivery["delivery_1061"].qualifying_outcomes == 13


def test_synthetic_statuses_and_no_duplication() -> None:
    as_of = date(2026, 5, 10)
    deliveries = [
        DeliveryRecord(
            delivery_id="d1",
            scope_id="s1",
            delivery_date=date(2026, 5, 1),
            impressions=1000,
            clicks=50,
            interactions=60,
            spend_usd=25.0,
            ad_id="ad_1",
        ),
        DeliveryRecord(
            delivery_id="d2",
            scope_id="s1",
            delivery_date=date(2026, 5, 2),
            impressions=1000,
            clicks=50,
            interactions=60,
            spend_usd=25.0,
            ad_id="ad_1",
        ),
    ]
    outcomes = [
        OutcomeReport(
            report_id="o1",
            delivery_id="d1",
            event="order",
            stage="outcome",
            count=5,
            reported_on=date(2026, 5, 5),
        ),
        OutcomeReport(
            report_id="o2",
            delivery_id="d2",
            event="order",
            stage="outcome",
            count=None,
            reported_on=date(2026, 5, 6),
            settles_on=date(2026, 5, 12),
        ),
    ]
    secondary = [
        SecondaryReport(
            report_id="sec1",
            delivery_id="d1",
            metric="return_rate",
            numerator=1,
            denominator=10,
            window_days=7,
            reported_on=date(2026, 5, 8),
        ),
        SecondaryReport(
            report_id="sec2",
            delivery_id="d2",
            metric="return_rate",
            numerator=0,
            denominator=0,
            window_days=7,
            reported_on=date(2026, 5, 9),
        ),
    ]

    placements = aggregate_placement_metrics(
        deliveries, outcomes, secondary, "order", "return_rate", as_of
    )
    assert len(placements) == 1
    p = placements[0]
    assert p.spend_usd == 50.0
    assert p.ctr == pytest.approx(100 / 2000)
    assert p.cpc_usd == pytest.approx(50.0 / 100)
    # Mixed confirmed + pending -> partial_window, never treated as 0
    assert p.outcome_status == "partial_window"
    assert p.qualifying_outcomes is None
    # Confirmed numerator/denominator = 1/10 -> 10.0%
    assert p.secondary_status == "confirmed"
    assert p.secondary_value_pct == pytest.approx(10.0)

    # Zero denominator -> unavailable
    zero_sec = [
        SecondaryReport(
            report_id="sec_z",
            delivery_id="d1",
            metric="return_rate",
            numerator=0,
            denominator=0,
            window_days=7,
            reported_on=date(2026, 5, 8),
        )
    ]
    p_zero = aggregate_placement_metrics(
        [deliveries[0]], [outcomes[0]], zero_sec, "order", "return_rate", as_of
    )[0]
    assert p_zero.secondary_status == "unavailable"
    assert p_zero.secondary_value_pct is None
    assert evaluate_secondary_limit(None, "unavailable", "<=", 10.0) is None
