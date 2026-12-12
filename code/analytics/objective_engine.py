"""Deterministic objective engine mapping MarketingRequest objectives to metrics."""

from __future__ import annotations

import math
import re
from typing import Literal, Optional, Sequence

from pydantic import BaseModel

from code.analytics.metrics import PlacementMetrics
from code.schemas import AdLimit, MarketingRequest, MetricStatus, PrimaryMetricReport

ObjectiveDirection = Literal["minimize", "maximize"]

_PER_AD_TERM_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\w+)",
    re.IGNORECASE,
)
_LIMIT_CONTRIBUTION_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s+per\s+qualifying\s+\w+",
    re.IGNORECASE,
)


class ObjectiveSpec(BaseModel):
    """Specification of an optimization objective."""

    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    direction: ObjectiveDirection
    metric_name: str
    unit: Literal["USD", "count"]


_OBJECTIVE_SPECS: dict[str, ObjectiveSpec] = {
    "cost_per_outcome": ObjectiveSpec(
        objective="cost_per_outcome",
        direction="minimize",
        metric_name="cost_per_outcome",
        unit="USD",
    ),
    "max_confirmed_outcomes": ObjectiveSpec(
        objective="max_confirmed_outcomes",
        direction="maximize",
        metric_name="max_confirmed_outcomes",
        unit="count",
    ),
    "net_value": ObjectiveSpec(
        objective="net_value",
        direction="maximize",
        metric_name="net_value",
        unit="USD",
    ),
}


def get_objective_spec(
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
) -> ObjectiveSpec:
    """Return the ``ObjectiveSpec`` for ``request.objective``."""
    spec = _OBJECTIVE_SPECS.get(objective)
    if spec is None:
        raise ValueError(f"Unsupported objective: {objective!r}")
    return spec


def extract_per_ad_contributions(
    question: str,
    ad_limits: Sequence[AdLimit] = (),
) -> dict[str, float]:
    """Extract per-ad unit contribution (USD) from ``question`` and ``ad_limits``.

    Parses clauses such as ``"$22 per qualifying unit for ad_09 and $25 for ad_11"``
    from ``request.question``, and approved ``ad_limits.reason`` entries such as
    ``"Contribution is $9.20 per qualifying order..."``.
    """
    contributions: dict[str, float] = {}

    for limit in ad_limits:
        reason_lower = limit.reason.lower()
        if "not approved" in reason_lower or "next-cycle" in reason_lower:
            continue
        match = _LIMIT_CONTRIBUTION_RE.search(limit.reason)
        if match:
            contributions[limit.ad_id] = float(match.group(1))

    for match in _PER_AD_TERM_RE.finditer(question):
        amount = float(match.group(1))
        ad_id = match.group(2)
        contributions[ad_id] = amount

    return contributions


def compute_net_value(
    qualifying_outcomes: int,
    spend_usd: float,
    outcome_value_usd: float,
    incentive_cost_usd: float = 0.0,
) -> float:
    """Compute net value: ``outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd``."""
    return qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd


def compute_projected_net_value(
    reservation_price_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
    unit_contribution_usd: float,
    incentive_cost_usd: float = 0.0,
) -> Optional[float]:
    """Compute projected net value for a full-budget reservation.

    Projects whole qualifying outcomes by multiplying ``reservation_price_usd`` by
    ``historical_outcomes / historical_spend_usd`` and rounding down, then subtracts
    per-order incentive and reservation price.
    """
    if historical_spend_usd <= 0:
        return None
    projected_outcomes = math.floor(
        reservation_price_usd * (historical_outcomes / historical_spend_usd)
    )
    return (
        projected_outcomes * (unit_contribution_usd - incentive_cost_usd)
        - reservation_price_usd
    )


def _resolve_unit_value(
    request: MarketingRequest,
    ad_id: str,
    per_ad_contributions: dict[str, float],
) -> Optional[float]:
    """Resolve the gross unit value/contribution in USD for an ad."""
    if ad_id in per_ad_contributions:
        return per_ad_contributions[ad_id]
    return request.outcome_value_usd


def compute_primary_metric(
    placement: PlacementMetrics,
    request: MarketingRequest,
    ad_limits: Sequence[AdLimit] = (),
    round_digits: Optional[int] = 2,
) -> PrimaryMetricReport:
    """Compute the primary ``PrimaryMetricReport`` for a placement."""
    spec = get_objective_spec(request.objective)
    outcomes = placement.qualifying_outcomes
    status: MetricStatus = placement.outcome_status

    if status != "confirmed" or outcomes is None:
        return PrimaryMetricReport(
            name=spec.metric_name,
            value=None,
            unit=spec.unit,
            status=status,
        )

    raw_value: Optional[float] = None
    if request.objective == "cost_per_outcome":
        if outcomes <= 0:
            return PrimaryMetricReport(
                name=spec.metric_name,
                value=None,
                unit=spec.unit,
                status="unavailable",
            )
        raw_value = placement.spend_usd / outcomes
    elif request.objective == "max_confirmed_outcomes":
        raw_value = float(outcomes)
    elif request.objective == "net_value":
        per_ad = extract_per_ad_contributions(request.question, ad_limits)
        unit_val = _resolve_unit_value(request, placement.ad_id, per_ad)
        if unit_val is None:
            return PrimaryMetricReport(
                name=spec.metric_name,
                value=None,
                unit=spec.unit,
                status="unavailable",
            )
        incentive = request.incentive_cost_usd or 0.0
        raw_value = compute_net_value(
            qualifying_outcomes=outcomes,
            spend_usd=placement.spend_usd,
            outcome_value_usd=unit_val,
            incentive_cost_usd=incentive,
        )

    if raw_value is not None and round_digits is not None and spec.unit == "USD":
        raw_value = round(raw_value, round_digits)

    return PrimaryMetricReport(
        name=spec.metric_name,
        value=raw_value,
        unit=spec.unit,
        status="confirmed",
    )
