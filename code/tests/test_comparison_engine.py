"""Tests for deterministic comparison_engine (Phase 4 verification)."""

from __future__ import annotations

from datetime import date

import pytest

from code.analytics.comparison_engine import (
    analyze_ab_test,
    analyze_all_ab_tests,
    compare_observational,
)
from code.ingestion import (
    load_marketing_requests,
    load_sample_marketing_requests,
)
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_limits,
    get_ads_for_campaign,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_secondary_by_deliveries,
)
from code.schemas import (
    ABTestRecord,
    AdVariant,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)


# ---------------------------------------------------------------------------
# Synthetic builder helpers
# ---------------------------------------------------------------------------


def _make_request(
    case_id: str = "case_syn",
    campaign_id: str = "camp_syn",
    as_of: date = date(2026, 6, 15),
    objective: str = "cost_per_outcome",
    success_event: str = "purchase",
    secondary_metric: str = "complaint_rate",
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 5.0,
) -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question="Synthetic comparison test",
        as_of=as_of,
        decision_deadline=date(2026, 6, 20),
        budget_usd=5000.0,
        objective=objective,  # type: ignore[arg-type]
        success_event=success_event,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_scope(
    scope_id: str = "scope_1",
    country: str = "US",
    region: str = "NA",
    audience: str = "broad",
    platform: str = "Meta",
    channel: str = "social",
    device: str = "mobile",
    os: str = "iOS",
    language: str = "en",
    age_band: str = "25-34",
) -> CaseScope:
    return CaseScope(
        scope_id=scope_id,
        case_id="case_syn",
        country=country,
        region=region,
        audience=audience,
        platform=platform,
        channel=channel,
        device=device,
        os=os,
        language=language,
        age_band=age_band,
        eligible=1,
        max_spend_usd=None,
    )


def _make_ad(
    ad_id: str = "ad_1",
    campaign_id: str = "camp_syn",
    brand: str = "BrandA",
    ad_source: str = "own",
    cta: str = "Shop Now",
    ad_copy: str = "Original copy",
    media_path: str | None = "media/v1.mp4",
) -> AdVariant:
    return AdVariant(
        ad_id=ad_id,
        campaign_id=campaign_id,
        brand=brand,
        ad_source=ad_source,  # type: ignore[arg-type]
        cta=cta,
        ad_copy=ad_copy,
        media_path=media_path,
    )


def _make_delivery(
    delivery_id: str,
    ad_id: str = "ad_1",
    scope_id: str = "scope_1",
    delivery_date: date = date(2026, 6, 10),
    impressions: int = 5000,
    clicks: int = 200,
    spend_usd: float = 500.0,
) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=delivery_id,
        ad_id=ad_id,
        scope_id=scope_id,
        delivery_date=delivery_date,
        impressions=impressions,
        clicks=clicks,
        interactions=clicks + 50,
        video_starts=None,
        spend_usd=spend_usd,
    )


def _make_outcome(
    report_id: str,
    delivery_id: str,
    event: str = "purchase",
    stage: str = "outcome",
    count: int | None = 50,
    reported_on: date = date(2026, 6, 12),
    settles_on: date | None = None,
) -> OutcomeReport:
    return OutcomeReport(
        report_id=report_id,
        delivery_id=delivery_id,
        event=event,
        stage=stage,  # type: ignore[arg-type]
        count=count,
        reported_on=reported_on,
        settles_on=settles_on,
    )


def _make_secondary(
    report_id: str,
    delivery_id: str,
    metric: str = "complaint_rate",
    numerator: int | None = 2,
    denominator: int = 200,
    window_days: int = 7,
    reported_on: date = date(2026, 6, 12),
    settles_on: date | None = None,
) -> SecondaryReport:
    return SecondaryReport(
        report_id=report_id,
        delivery_id=delivery_id,
        metric=metric,
        numerator=numerator,
        denominator=denominator,
        window_days=window_days,
        reported_on=reported_on,
        settles_on=settles_on,
    )


def _make_ab_record(
    comparison_id: str,
    arm_id: str,
    delivery_id: str,
    changed_element: str = "Changed opening line.",
    held_fixed: str = "Both arms shared audience, placement, and CTA.",
    assignment_method: str = "Randomized 50/50 split.",
    reported_on: date = date(2026, 6, 12),
) -> ABTestRecord:
    return ABTestRecord(
        comparison_id=comparison_id,
        arm_id=arm_id,
        delivery_id=delivery_id,
        changed_element=changed_element,
        held_fixed=held_fixed,
        assignment_method=assignment_method,
        reported_on=reported_on,
    )


def _load_real_case(case_id: str):
    reqs = {r.case_id: r for r in load_marketing_requests()}
    reqs.update({r.case_id: r for r in load_sample_marketing_requests()})
    req = reqs[case_id]
    scopes = get_case_scopes(case_id)
    scope_ids = [s.scope_id for s in scopes]
    deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
    delivery_ids = [d.delivery_id for d in deliveries]
    ab_records = get_ab_tests_by_deliveries(delivery_ids, req.as_of)
    outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
    secondaries = get_secondary_by_deliveries(delivery_ids, req.as_of)
    ads = {a.ad_id: a for a in get_ads_for_campaign(req.campaign_id)}
    limits = get_ad_limits(scope_ids, req.as_of)
    return req, {s.scope_id: s for s in scopes}, deliveries, ab_records, outcomes, secondaries, ads, limits


# ---------------------------------------------------------------------------
# 1. Completed A/B tests from real data
# ---------------------------------------------------------------------------


def test_real_case_01_ab_test_01_single_element() -> None:
    req, scopes_by_id, dels, ab, outs, secs, ads, limits = _load_real_case("case_01")
    res = analyze_ab_test("ab-test_01", ab, dels, outs, secs, req, scopes_by_id, ads, limits)

    assert res.comparison_id == "ab-test_01"
    assert res.comparison_kind == "ab_test"
    assert res.status == "analyzed"
    assert res.causal_permitted is True
    assert res.single_element_attribution_permitted is True
    assert res.varied == ["video attached versus text only"]
    assert res.comparability.is_comparable is True
    assert res.comparability.pooling_permitted is True
    assert res.comparability.matching_window_days is True
    assert res.comparability.is_complete is True

    assert len(res.compared_entities) == 2
    arm_a, arm_b = res.compared_entities
    assert arm_a.delivery_ids == ["delivery_01"]
    assert arm_b.delivery_ids == ["delivery_02"]
    assert arm_a.primary_metric.value == pytest.approx(6.0)
    assert arm_b.primary_metric.value == pytest.approx(9.0)
    assert res.primary_difference is not None
    assert res.primary_difference.absolute_diff == pytest.approx(3.0)
    assert res.secondary_difference is not None
    assert res.secondary_difference.absolute_diff == pytest.approx(-8.0)

    assert res.uncertainty is not None
    assert res.uncertainty.ctr_comparison is not None
    assert res.uncertainty.secondary_comparison is not None
    assert any("currency/cost" in n for n in res.uncertainty.notes)

    item = res.to_comparison_item()
    assert item.comparison_id == "ab-test_01"
    assert item.arms == ["arm_01", "arm_02"]


def test_real_case_32_ab_test_32_completed() -> None:
    req, scopes_by_id, dels, ab, outs, secs, ads, limits = _load_real_case("case_32")
    res = analyze_ab_test("ab-test_32", ab, dels, outs, secs, req, scopes_by_id, ads, limits)

    assert res.status == "analyzed"
    assert res.causal_permitted is True
    assert res.single_element_attribution_permitted is False
    assert res.varied == ["flavor", "composition"]
    assert res.primary_difference is not None
    assert res.primary_difference.entity_a_value == pytest.approx(2.0)
    assert res.primary_difference.entity_b_value == pytest.approx(3.0)
    assert res.primary_difference.absolute_diff == pytest.approx(1.0)


def test_real_case_107_ab_test_107_multi_delivery_arm_pooling() -> None:
    req, scopes_by_id, dels, ab, outs, secs, ads, limits = _load_real_case("case_107")
    res = analyze_ab_test("ab-test_107", ab, dels, outs, secs, req, scopes_by_id, ads, limits)

    assert res.status == "analyzed"
    assert res.causal_permitted is True
    assert res.single_element_attribution_permitted is True
    assert res.comparability.pooling_permitted is True
    assert res.varied == ["opening line"]

    arm_a, arm_b = res.compared_entities
    assert arm_a.delivery_ids == ["delivery_573"]
    assert arm_b.delivery_ids == ["delivery_574", "delivery_575"]
    assert arm_a.primary_metric.status == "confirmed"
    assert arm_b.primary_metric.status == "confirmed"
    assert arm_a.primary_metric.value == pytest.approx(7.28)
    assert arm_b.primary_metric.value == pytest.approx(3.47)


def test_analyze_all_ab_tests_real_case_01() -> None:
    req, scopes_by_id, dels, ab, outs, secs, ads, limits = _load_real_case("case_01")
    results = analyze_all_ab_tests(ab, dels, outs, secs, req, scopes_by_id, ads, limits)
    assert len(results) >= 1
    assert any(r.comparison_id == "ab-test_01" for r in results)


# ---------------------------------------------------------------------------
# 2. Multi-element A/B tests
# ---------------------------------------------------------------------------


def test_real_case_127_ab_test_127_multi_element_blocks_single_attribution() -> None:
    req, scopes_by_id, dels, ab, outs, secs, ads, limits = _load_real_case("case_127")
    res = analyze_ab_test("ab-test_127", ab, dels, outs, secs, req, scopes_by_id, ads, limits)

    assert res.status == "analyzed"
    assert res.causal_permitted is True
    assert res.single_element_attribution_permitted is False
    assert set(res.varied) == {"CTA", "presentation"}
    assert "NOT permitted" in res.causal_rationale


def test_synthetic_multi_element_ab_test() -> None:
    req = _make_request()
    scope = _make_scope("s1")
    ad_a = _make_ad("ad_a", cta="Learn More", ad_copy="Copy A", media_path="m/a.mp4")
    ad_b = _make_ad("ad_b", cta="Buy Now", ad_copy="Copy B", media_path="m/b.mp4")
    dels = [
        _make_delivery("d1", ad_id="ad_a", scope_id="s1"),
        _make_delivery("d2", ad_id="ad_b", scope_id="s1"),
    ]
    outs = [_make_outcome("o1", "d1", count=40), _make_outcome("o2", "d2", count=60)]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]
    ab = [
        _make_ab_record("ab_syn", "arm_01", "d1", changed_element="Control arm."),
        _make_ab_record("ab_syn", "arm_02", "d2", changed_element="CTA changed and presentation updated."),
    ]

    res = analyze_ab_test(
        "ab_syn",
        ab,
        dels,
        outs,
        secs,
        req,
        scopes_by_id={"s1": scope},
        ads_by_id={"ad_a": ad_a, "ad_b": ad_b},
    )
    assert res.status == "analyzed"
    assert res.causal_permitted is True
    assert res.single_element_attribution_permitted is False
    assert len(res.varied) >= 2


# ---------------------------------------------------------------------------
# 3. Incomplete / non-comparable A/B tests
# ---------------------------------------------------------------------------


def test_ab_test_pending_arm_is_incomplete() -> None:
    req = _make_request(as_of=date(2026, 6, 15))
    scope = _make_scope("s1")
    dels = [_make_delivery("d1"), _make_delivery("d2")]
    outs = [
        _make_outcome("o1", "d1", count=40),
        _make_outcome("o2", "d2", count=None, settles_on=date(2026, 6, 18)),
    ]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]
    ab = [
        _make_ab_record("ab_pend", "arm_01", "d1"),
        _make_ab_record("ab_pend", "arm_02", "d2"),
    ]

    res = analyze_ab_test("ab_pend", ab, dels, outs, secs, req, scopes_by_id={"s1": scope})
    assert res.status == "incomplete"
    assert res.comparability.is_comparable is True
    assert res.comparability.is_complete is False
    assert res.causal_permitted is False
    assert res.single_element_attribution_permitted is False
    assert res.compared_entities[1].is_pending_or_incomplete is True


def test_ab_test_mismatched_window_days_is_non_comparable() -> None:
    req = _make_request()
    scope = _make_scope("s1")
    dels = [_make_delivery("d1"), _make_delivery("d2")]
    outs = [_make_outcome("o1", "d1"), _make_outcome("o2", "d2")]
    secs = [
        _make_secondary("sec1", "d1", window_days=3),
        _make_secondary("sec2", "d2", window_days=7),
    ]
    ab = [
        _make_ab_record("ab_win", "arm_01", "d1"),
        _make_ab_record("ab_win", "arm_02", "d2"),
    ]

    res = analyze_ab_test("ab_win", ab, dels, outs, secs, req, scopes_by_id={"s1": scope})
    assert res.status == "non_comparable"
    assert res.comparability.matching_window_days is False
    assert res.comparability.is_comparable is False
    assert res.causal_permitted is False


def test_ab_test_as_of_cutoff_excludes_future_records_and_reports() -> None:
    req = _make_request(as_of=date(2026, 6, 11))
    scope = _make_scope("s1")
    dels = [_make_delivery("d1", delivery_date=date(2026, 6, 10)), _make_delivery("d2", delivery_date=date(2026, 6, 10))]
    # Outcome for d2 is reported after as_of
    outs = [
        _make_outcome("o1", "d1", reported_on=date(2026, 6, 11)),
        _make_outcome("o2", "d2", reported_on=date(2026, 6, 14)),
    ]
    secs = [
        _make_secondary("sec1", "d1", reported_on=date(2026, 6, 11)),
        _make_secondary("sec2", "d2", reported_on=date(2026, 6, 11)),
    ]
    ab = [
        _make_ab_record("ab_cutoff", "arm_01", "d1", reported_on=date(2026, 6, 11)),
        _make_ab_record("ab_cutoff", "arm_02", "d2", reported_on=date(2026, 6, 11)),
    ]

    res = analyze_ab_test("ab_cutoff", ab, dels, outs, secs, req, scopes_by_id={"s1": scope})
    assert res.status == "incomplete"
    assert res.causal_permitted is False

    # If as_of is before ab_records.reported_on, no records exist yet
    early_req = _make_request(as_of=date(2026, 6, 9))
    assert analyze_all_ab_tests(ab, dels, outs, secs, early_req) == []
    with pytest.raises(ValueError, match="No A/B test records"):
        analyze_ab_test("ab_cutoff", ab, dels, outs, secs, early_req)


def test_ab_test_non_random_assignment_blocks_pooling_and_causality() -> None:
    req = _make_request()
    scope = _make_scope("s1")
    dels = [_make_delivery("d1"), _make_delivery("d2")]
    outs = [_make_outcome("o1", "d1"), _make_outcome("o2", "d2")]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]
    ab = [
        _make_ab_record("ab_nr", "arm_01", "d1", assignment_method="Automatic audience expansion enabled."),
        _make_ab_record("ab_nr", "arm_02", "d2", assignment_method="Automatic audience expansion enabled."),
    ]

    res = analyze_ab_test("ab_nr", ab, dels, outs, secs, req, scopes_by_id={"s1": scope})
    assert res.status == "non_comparable"
    assert res.comparability.pooling_permitted is False
    assert res.comparability.is_comparable is False
    assert res.causal_permitted is False


# ---------------------------------------------------------------------------
# 4. Observational comparisons (causal_permitted must always be False)
# ---------------------------------------------------------------------------


def test_observational_same_ad_across_markets() -> None:
    req = _make_request()
    ad = _make_ad("ad_1")
    scope_us = _make_scope("s_us", country="US", region="NA")
    scope_uk = _make_scope("s_uk", country="UK", region="EMEA")
    d1 = [_make_delivery("d1", ad_id="ad_1", scope_id="s_us")]
    d2 = [_make_delivery("d2", ad_id="ad_1", scope_id="s_uk")]
    outs = [_make_outcome("o1", "d1", count=50), _make_outcome("o2", "d2", count=80)]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]

    res = compare_observational(
        comparison_kind="same_ad_across_markets",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope_us,
        scope_b=scope_uk,
        ad_a=ad,
        ad_b=ad,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "analyzed"
    assert res.comparability.is_comparable is True
    assert res.causal_permitted is False
    assert res.single_element_attribution_permitted is False
    assert "ad (ad_1)" in res.held_fixed


def test_observational_creative_variants() -> None:
    req = _make_request()
    scope = _make_scope("s1")
    ad_a = _make_ad("ad_a", campaign_id="camp_syn")
    ad_b = _make_ad("ad_b", campaign_id="camp_syn")
    d1 = [_make_delivery("d1", ad_id="ad_a", scope_id="s1")]
    d2 = [_make_delivery("d2", ad_id="ad_b", scope_id="s1")]
    outs = [_make_outcome("o1", "d1", count=40), _make_outcome("o2", "d2", count=60)]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]

    res = compare_observational(
        comparison_kind="creative_variants",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope,
        scope_b=scope,
        ad_a=ad_a,
        ad_b=ad_b,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "analyzed"
    assert res.comparability.is_comparable is True
    assert res.causal_permitted is False
    assert res.single_element_attribution_permitted is False


def test_observational_peer_benchmark() -> None:
    req = _make_request()
    scope_a = _make_scope("s_own", platform="Meta")
    scope_b = _make_scope("s_peer", platform="TikTok")
    ad_own = _make_ad("ad_own", brand="OwnBrand", ad_source="own")
    ad_peer = _make_ad("ad_peer", brand="PeerBrand", ad_source="peer")
    d1 = [_make_delivery("d1", ad_id="ad_own", scope_id="s_own")]
    d2 = [_make_delivery("d2", ad_id="ad_peer", scope_id="s_peer")]
    outs = [_make_outcome("o1", "d1", count=40), _make_outcome("o2", "d2", count=70)]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]

    res = compare_observational(
        comparison_kind="peer_benchmark",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope_a,
        scope_b=scope_b,
        ad_a=ad_own,
        ad_b=ad_peer,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "analyzed"
    assert res.comparability.is_comparable is True
    assert res.causal_permitted is False
    assert res.single_element_attribution_permitted is False
    assert any("Peer placement differs" in w for w in res.comparability.warnings)


# ---------------------------------------------------------------------------
# 5. Incomparable observational pairs
# ---------------------------------------------------------------------------


def test_observational_incomparable_missing_deliveries_as_of() -> None:
    req = _make_request(as_of=date(2026, 6, 15))
    scope_us = _make_scope("s_us", country="US")
    scope_uk = _make_scope("s_uk", country="UK")
    ad = _make_ad("ad_1")
    d1 = [_make_delivery("d1", ad_id="ad_1", scope_id="s_us", delivery_date=date(2026, 6, 10))]
    # d2 is after as_of -> no valid deliveries for entity B
    d2 = [_make_delivery("d2", ad_id="ad_1", scope_id="s_uk", delivery_date=date(2026, 6, 20))]
    outs = [_make_outcome("o1", "d1"), _make_outcome("o2", "d2")]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]

    res = compare_observational(
        comparison_kind="same_ad_across_markets",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope_us,
        scope_b=scope_uk,
        ad_a=ad,
        ad_b=ad,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "non_comparable"
    assert res.comparability.same_qualifying_event is False
    assert res.comparability.is_comparable is False
    assert res.causal_permitted is False


def test_observational_incomparable_window_days_mismatch() -> None:
    req = _make_request()
    scope = _make_scope("s1")
    ad_a = _make_ad("ad_a")
    ad_b = _make_ad("ad_b")
    d1 = [_make_delivery("d1", ad_id="ad_a", scope_id="s1")]
    d2 = [_make_delivery("d2", ad_id="ad_b", scope_id="s1")]
    outs = [_make_outcome("o1", "d1"), _make_outcome("o2", "d2")]
    secs = [
        _make_secondary("sec1", "d1", window_days=3),
        _make_secondary("sec2", "d2", window_days=7),
    ]

    res = compare_observational(
        comparison_kind="creative_variants",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope,
        scope_b=scope,
        ad_a=ad_a,
        ad_b=ad_b,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "non_comparable"
    assert res.comparability.matching_window_days is False
    assert res.comparability.is_comparable is False
    assert res.causal_permitted is False


def test_observational_incomparable_confounded_market_or_campaign() -> None:
    req = _make_request()
    scope_us = _make_scope("s_us", country="US", platform="Meta")
    scope_uk = _make_scope("s_uk", country="UK", platform="TikTok")
    ad_a = _make_ad("ad_a", campaign_id="camp_1")
    ad_b = _make_ad("ad_b", campaign_id="camp_2")
    d1 = [_make_delivery("d1", ad_id="ad_a", scope_id="s_us")]
    d2 = [_make_delivery("d2", ad_id="ad_b", scope_id="s_uk")]
    outs = [_make_outcome("o1", "d1"), _make_outcome("o2", "d2")]
    secs = [_make_secondary("sec1", "d1"), _make_secondary("sec2", "d2")]

    res = compare_observational(
        comparison_kind="creative_variants",
        entity_a_deliveries=d1,
        entity_b_deliveries=d2,
        scope_a=scope_us,
        scope_b=scope_uk,
        ad_a=ad_a,
        ad_b=ad_b,
        outcome_reports=outs,
        secondary_reports=secs,
        request=req,
    )
    assert res.status == "non_comparable"
    assert res.comparability.comparable_scope_audience_placement is False
    assert res.comparability.is_comparable is False
    assert res.causal_permitted is False
