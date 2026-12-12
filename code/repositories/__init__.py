"""Read-only SQLite and markdown repositories for dataset access."""

from code.repositories.ad_repository import get_ad_by_id, get_ads_for_campaign
from code.repositories.base import (
    build_in_placeholders,
    fetch_all,
    fetch_one,
    get_readonly_connection,
    normalize_as_of,
)
from code.repositories.brief_repository import get_campaign_brief
from code.repositories.delivery_repository import get_deliveries_by_scopes
from code.repositories.experiment_repository import get_ab_tests_by_deliveries
from code.repositories.limits_repository import get_ad_limits
from code.repositories.outcome_repository import get_outcomes_by_deliveries
from code.repositories.scope_repository import (
    get_case_scopes,
    get_peer_scopes_for_campaign,
)
from code.repositories.secondary_repository import get_secondary_by_deliveries
from code.repositories.video_repository import get_video_segments_by_deliveries

__all__ = [
    "build_in_placeholders",
    "fetch_all",
    "fetch_one",
    "get_ab_tests_by_deliveries",
    "get_ad_by_id",
    "get_ad_limits",
    "get_ads_for_campaign",
    "get_campaign_brief",
    "get_case_scopes",
    "get_deliveries_by_scopes",
    "get_outcomes_by_deliveries",
    "get_peer_scopes_for_campaign",
    "get_readonly_connection",
    "get_secondary_by_deliveries",
    "get_video_segments_by_deliveries",
    "normalize_as_of",
]
