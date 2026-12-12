"""Deterministic analytics modules for metrics aggregation and objective evaluation."""

from code.analytics.budget_optimizer import (
    BudgetOptimizationResult,
    CandidateEvaluation,
    DecisionChangeTrigger,
    UnallocatedReason,
    optimize_budget,
)
from code.analytics.metrics import (
    PlacementMetrics,
    aggregate_placement_metrics,
    build_decision_metric_item,
    evaluate_secondary_limit,
)
from code.analytics.objective_engine import (
    ObjectiveSpec,
    compute_net_value,
    compute_primary_metric,
    compute_projected_net_value,
    extract_per_ad_contributions,
    get_objective_spec,
)

__all__ = [
    "BudgetOptimizationResult",
    "CandidateEvaluation",
    "DecisionChangeTrigger",
    "ObjectiveSpec",
    "PlacementMetrics",
    "UnallocatedReason",
    "aggregate_placement_metrics",
    "build_decision_metric_item",
    "compute_net_value",
    "compute_primary_metric",
    "compute_projected_net_value",
    "evaluate_secondary_limit",
    "extract_per_ad_contributions",
    "get_objective_spec",
    "optimize_budget",
]
