"""Tests for all 9 read-only repositories against real dataset records."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from code.config import DB_PATHS
from code.ingestion import load_marketing_requests, load_sample_marketing_requests
from code.repositories import (
    get_ab_tests_by_deliveries,
    get_ad_by_id,
    get_ad_limits,
    get_ads_for_campaign,
    get_campaign_brief,
    get_case_scopes,
    get_deliveries_by_scopes,
    get_outcomes_by_deliveries,
    get_peer_scopes_for_campaign,
    get_readonly_connection,
    get_secondary_by_deliveries,
    get_video_segments_by_deliveries,
)


def _all_requests_by_id():
    return {
        req.case_id: req
        for req in (load_sample_marketing_requests() + load_marketing_requests())
    }


def test_readonly_sqlite_enforcement() -> None:
    for db_name, db_path in DB_PATHS.items():
        with get_readonly_connection(db_path) as conn:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE _readonly_test (id INTEGER)")


def test_brief_repository_real_campaigns() -> None:
    brief_03 = get_campaign_brief("campaign_03")
    assert brief_03 is not None
    assert brief_03.campaign_id == "campaign_03"
    assert brief_03.title

    brief_02 = get_campaign_brief("campaign_02")
    assert brief_02 is not None
    assert brief_02.campaign_id == "campaign_02"

    assert get_campaign_brief("campaign_does_not_exist") is None


def test_case_01_all_repositories() -> None:
    reqs = _all_requests_by_id()
    req = reqs["case_01"]

    scopes = get_case_scopes("case_01")
    assert len(scopes) == 2
    assert all(s.case_id == "case_01" for s in scopes)
    scope_ids = [s.scope_id for s in scopes]

    peer_scopes = get_peer_scopes_for_campaign(req.campaign_id)
    assert len(peer_scopes) == 4
    assert all(s.case_id is None for s in peer_scopes)

    ads = get_ads_for_campaign(req.campaign_id)
    assert len(ads) == 9
    assert any(a.ad_source == "peer" for a in ads)
    assert any(a.ad_source != "peer" for a in ads)
    single_ad = get_ad_by_id(ads[0].ad_id)
    assert single_ad is not None
    assert single_ad.ad_id == ads[0].ad_id
    assert get_ad_by_id("nonexistent_ad_id") is None

    deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
    assert len(deliveries) == 4
    assert all(d.delivery_date <= req.as_of for d in deliveries)
    delivery_ids = [d.delivery_id for d in deliveries]

    outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
    assert len(outcomes) == 8
    assert all(o.reported_on <= req.as_of for o in outcomes)

    secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)
    assert len(secondary) == 4
    assert all(s.reported_on <= req.as_of for s in secondary)
    pending_sec = [s for s in secondary if s.numerator is None]
    assert len(pending_sec) == 1
    assert pending_sec[0].settles_on is not None

    limits = get_ad_limits(scope_ids, req.as_of)
    assert len(limits) == 1
    assert limits[0].reported_on <= req.as_of
    assert limits[0].effective_on <= req.as_of

    ab_tests = get_ab_tests_by_deliveries(delivery_ids, req.as_of)
    assert len(ab_tests) == 2
    assert all(t.reported_on <= req.as_of for t in ab_tests)

    video_segments = get_video_segments_by_deliveries(delivery_ids, req.as_of)
    assert len(video_segments) == 4
    assert all(v.reported_on <= req.as_of for v in video_segments)


def test_case_36_repositories() -> None:
    reqs = _all_requests_by_id()
    req = reqs["case_36"]

    scopes = get_case_scopes("case_36")
    assert len(scopes) == 1
    scope_ids = [s.scope_id for s in scopes]

    peer_scopes = get_peer_scopes_for_campaign(req.campaign_id)
    assert len(peer_scopes) == 4
    assert all(s.case_id is None for s in peer_scopes)

    ads = get_ads_for_campaign(req.campaign_id)
    assert len(ads) == 7

    deliveries = get_deliveries_by_scopes(scope_ids, req.as_of)
    assert len(deliveries) == 2
    delivery_ids = [d.delivery_id for d in deliveries]

    outcomes = get_outcomes_by_deliveries(delivery_ids, req.as_of)
    assert len(outcomes) == 4
    assert all(o.reported_on <= req.as_of for o in outcomes)

    secondary = get_secondary_by_deliveries(delivery_ids, req.as_of)
    assert len(secondary) == 2
    assert all(s.reported_on <= req.as_of for s in secondary)


def test_as_of_cutoff_excludes_future_reported_and_effective_dates() -> None:
    reqs = _all_requests_by_id()

    # case_01 has a secondary report with reported_on > as_of
    req_01 = reqs["case_01"]
    dels_01 = get_deliveries_by_scopes(
        [s.scope_id for s in get_case_scopes("case_01")], req_01.as_of
    )
    dids_01 = [d.delivery_id for d in dels_01]
    sec_at_cutoff = get_secondary_by_deliveries(dids_01, req_01.as_of)
    sec_unbounded = get_secondary_by_deliveries(dids_01, "2099-12-31")
    assert len(sec_unbounded) > len(sec_at_cutoff)
    assert any(s.reported_on > req_01.as_of for s in sec_unbounded)

    # case_58 has an outcome report with reported_on > as_of
    req_58 = reqs["case_58"]
    dels_58 = get_deliveries_by_scopes(
        [s.scope_id for s in get_case_scopes("case_58")], req_58.as_of
    )
    dids_58 = [d.delivery_id for d in dels_58]
    out_at_cutoff = get_outcomes_by_deliveries(dids_58, req_58.as_of)
    out_unbounded = get_outcomes_by_deliveries(dids_58, "2099-12-31")
    assert len(out_unbounded) > len(out_at_cutoff)
    assert any(o.reported_on > req_58.as_of for o in out_unbounded)

    # case_50 has an ad_limit excluded at as_of
    req_50 = reqs["case_50"]
    sids_50 = [s.scope_id for s in get_case_scopes("case_50")]
    lim_at_cutoff = get_ad_limits(sids_50, req_50.as_of)
    lim_unbounded = get_ad_limits(sids_50, "2099-12-31")
    assert len(lim_unbounded) > len(lim_at_cutoff)
    assert any(
        lim.reported_on > req_50.as_of or lim.effective_on > req_50.as_of
        for lim in lim_unbounded
    )


def test_ad_limits_effective_on_cutoff_independent_of_reported_on(tmp_path: Path) -> None:
    db_path = tmp_path / "ad_limits_test.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE ad_limits (
                limit_id TEXT PRIMARY KEY,
                scope_id TEXT,
                ad_id TEXT,
                max_spend_usd REAL,
                remaining_capacity INTEGER,
                effective_on TEXT,
                reported_on TEXT,
                reason TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("lim_ok", "scope_1", "ad_1", 500.0, 10, "2026-06-01", "2026-06-01", "cap"),
                ("lim_future_eff", "scope_1", "ad_2", 300.0, 5, "2026-06-10", "2026-06-01", "future"),
                ("lim_future_rep", "scope_1", "ad_3", 200.0, 2, "2026-06-01", "2026-06-10", "late_rep"),
            ],
        )
        conn.commit()

    limits = get_ad_limits(["scope_1"], "2026-06-05", db_path=db_path)
    assert [lim.limit_id for lim in limits] == ["lim_ok"]


def test_pending_outcomes_preserved_not_converted_to_zero() -> None:
    reqs = _all_requests_by_id()
    req_43 = reqs["case_43"]
    sids_43 = [s.scope_id for s in get_case_scopes("case_43")]
    dels_43 = get_deliveries_by_scopes(sids_43, req_43.as_of)
    outs_43 = get_outcomes_by_deliveries([d.delivery_id for d in dels_43], req_43.as_of)

    pending_outs = [o for o in outs_43 if o.count is None]
    assert len(pending_outs) >= 1
    assert all(o.count is None for o in pending_outs)
    assert all(o.settles_on is not None for o in pending_outs)


def test_empty_inputs_return_empty_lists() -> None:
    assert get_case_scopes("nonexistent_case") == []
    assert get_peer_scopes_for_campaign("nonexistent_campaign") == []
    assert get_ads_for_campaign("nonexistent_campaign") == []
    assert get_deliveries_by_scopes([], "2026-06-05") == []
    assert get_outcomes_by_deliveries([], "2026-06-05") == []
    assert get_secondary_by_deliveries([], "2026-06-05") == []
    assert get_ad_limits([], "2026-06-05") == []
    assert get_ab_tests_by_deliveries([], "2026-06-05") == []
    assert get_video_segments_by_deliveries([], "2026-06-05") == []
