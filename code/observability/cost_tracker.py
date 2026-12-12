"""Configurable USD cost calculation and evaluation/usage_report.md generation."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from code.config import REPO_ROOT
from code.observability.token_tracker import ModelTokenSummary, TokenTracker


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing for a model."""

    provider: str
    model_name: str
    input_cost_per_1m_tokens: float = Field(ge=0.0)
    output_cost_per_1m_tokens: float = Field(ge=0.0)


# Default configurable pricing table (USD per 1M tokens).
# Callers can override or extend this via CostTracker(pricing=...).
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(
        provider="google",
        model_name="gemini-2.5-flash",
        input_cost_per_1m_tokens=0.30,
        output_cost_per_1m_tokens=2.50,
    ),
    "gemini-2.5-pro": ModelPricing(
        provider="google",
        model_name="gemini-2.5-pro",
        input_cost_per_1m_tokens=1.25,
        output_cost_per_1m_tokens=10.00,
    ),
    "gemini-2.0-flash": ModelPricing(
        provider="google",
        model_name="gemini-2.0-flash",
        input_cost_per_1m_tokens=0.10,
        output_cost_per_1m_tokens=0.40,
    ),
}


class ModelCostBreakdown(BaseModel):
    """Per-model token usage and estimated USD cost."""

    provider: str
    model_name: str
    call_count: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_sec: float
    error_count: int
    pricing_available: bool
    input_cost_per_1m_tokens: Optional[float] = None
    output_cost_per_1m_tokens: Optional[float] = None
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float


class UsageCostSummary(BaseModel):
    """Overall token usage, cost totals, per-request averages, and per-model breakdown."""

    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    run_label: str = "Full Dataset Run"
    total_requests: int
    total_calls: int
    total_cache_hits: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    avg_tokens_per_request: float
    total_cost_usd: float
    avg_cost_per_request: float
    total_latency_sec: float
    total_errors: int
    models: list[ModelCostBreakdown] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CostTracker:
    """Computes USD costs from actual TokenTracker records and renders usage_report.md."""

    def __init__(
        self, pricing: dict[str, ModelPricing] | None = None
    ) -> None:
        self.pricing: dict[str, ModelPricing] = dict(DEFAULT_MODEL_PRICING)
        if pricing:
            self.pricing.update(pricing)

    def get_pricing(self, model_name: str) -> ModelPricing | None:
        """Look up configured pricing by exact or normalized model name."""
        if model_name in self.pricing:
            return self.pricing[model_name]
        # Handle optional provider prefix like "models/gemini-2.5-flash"
        short_name = model_name.split("/")[-1]
        return self.pricing.get(short_name)

    def estimate_tokens_cost_usd(
        self, model_name: str, input_tokens: int, output_tokens: int
    ) -> tuple[float, float, float, bool]:
        """Return (input_cost_usd, output_cost_usd, total_cost_usd, pricing_available)."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        model_pricing = self.get_pricing(model_name)
        if model_pricing is None:
            return 0.0, 0.0, 0.0, False

        in_cost = (input_tokens / 1_000_000.0) * model_pricing.input_cost_per_1m_tokens
        out_cost = (
            output_tokens / 1_000_000.0
        ) * model_pricing.output_cost_per_1m_tokens
        return in_cost, out_cost, in_cost + out_cost, True

    def summarize(
        self,
        tracker: TokenTracker,
        *,
        total_requests: int | None = None,
        run_label: str = "Full Dataset Run",
    ) -> UsageCostSummary:
        """Aggregate actual recorded token counts and compute estimated USD costs."""
        model_summaries: list[ModelTokenSummary] = tracker.get_model_summaries()
        totals = tracker.get_totals()

        req_count = (
            total_requests if total_requests is not None else totals["case_count"]
        )
        if req_count < 0:
            raise ValueError("total_requests must be non-negative")

        breakdowns: list[ModelCostBreakdown] = []
        warnings: list[str] = []
        total_cost = 0.0

        for m in model_summaries:
            in_cost, out_cost, m_cost, has_pricing = self.estimate_tokens_cost_usd(
                m.model_name, m.input_tokens, m.output_tokens
            )
            p = self.get_pricing(m.model_name)
            if not has_pricing:
                warnings.append(
                    f"No pricing configured for model '{m.model_name}' (provider '{m.provider}'); cost reported as $0.000000."
                )
            total_cost += m_cost
            breakdowns.append(
                ModelCostBreakdown(
                    provider=m.provider,
                    model_name=m.model_name,
                    call_count=m.call_count,
                    cache_hits=m.cache_hits,
                    input_tokens=m.input_tokens,
                    output_tokens=m.output_tokens,
                    total_tokens=m.total_tokens,
                    latency_sec=m.latency_sec,
                    error_count=m.error_count,
                    pricing_available=has_pricing,
                    input_cost_per_1m_tokens=(
                        p.input_cost_per_1m_tokens if p else None
                    ),
                    output_cost_per_1m_tokens=(
                        p.output_cost_per_1m_tokens if p else None
                    ),
                    input_cost_usd=in_cost,
                    output_cost_usd=out_cost,
                    total_cost_usd=m_cost,
                )
            )

        total_tokens = totals["total_tokens"]
        avg_tokens = (total_tokens / req_count) if req_count > 0 else 0.0
        avg_cost = (total_cost / req_count) if req_count > 0 else 0.0

        return UsageCostSummary(
            run_label=run_label,
            total_requests=req_count,
            total_calls=totals["call_count"],
            total_cache_hits=totals["cache_hits"],
            total_input_tokens=totals["input_tokens"],
            total_output_tokens=totals["output_tokens"],
            total_tokens=total_tokens,
            avg_tokens_per_request=avg_tokens,
            total_cost_usd=total_cost,
            avg_cost_per_request=avg_cost,
            total_latency_sec=totals["latency_sec"],
            total_errors=totals["error_count"],
            models=breakdowns,
            warnings=warnings,
        )

    def render_usage_report_markdown(
        self,
        tracker: TokenTracker,
        *,
        total_requests: int | None = None,
        run_label: str = "Full Dataset Run",
    ) -> str:
        """Render evaluation/usage_report.md markdown from actual recorded usage."""
        summary = self.summarize(
            tracker, total_requests=total_requests, run_label=run_label
        )

        lines: list[str] = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Run:** {summary.run_label}",
            f"- **Generated (UTC):** {summary.generated_at}",
            f"- **Total Requests in Run:** {summary.total_requests}",
            f"- **Total Model Calls:** {summary.total_calls}",
            f"- **Cache Hits:** {summary.total_cache_hits}",
            f"- **Errors:** {summary.total_errors}",
            f"- **Total LLM Latency (sec):** {summary.total_latency_sec:.3f}",
            "",
            "## Overall Totals and Per-Request Averages",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Requests in Run | {summary.total_requests} |",
            f"| Total Model Calls | {summary.total_calls} |",
            f"| Total Input Tokens | {summary.total_input_tokens:,} |",
            f"| Total Output Tokens | {summary.total_output_tokens:,} |",
            f"| Total Tokens | {summary.total_tokens:,} |",
            f"| Average Tokens per Request | {summary.avg_tokens_per_request:,.2f} |",
            f"| Estimated Total Cost (USD) | ${summary.total_cost_usd:.6f} |",
            f"| Estimated Cost per Request (USD) | ${summary.avg_cost_per_request:.6f} |",
            "",
            "## Per-Model Breakdown",
            "",
        ]

        if summary.models:
            lines.extend(
                [
                    "| Provider | Model Name | Calls | Cache Hits | Input Tokens | Output Tokens | Total Tokens | Input $/1M | Output $/1M | Estimated Cost (USD) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for m in summary.models:
                in_rate = (
                    f"${m.input_cost_per_1m_tokens:.2f}"
                    if m.input_cost_per_1m_tokens is not None
                    else "N/A"
                )
                out_rate = (
                    f"${m.output_cost_per_1m_tokens:.2f}"
                    if m.output_cost_per_1m_tokens is not None
                    else "N/A"
                )
                lines.append(
                    f"| {m.provider} | {m.model_name} | {m.call_count} | {m.cache_hits} | "
                    f"{m.input_tokens:,} | {m.output_tokens:,} | {m.total_tokens:,} | "
                    f"{in_rate} | {out_rate} | ${m.total_cost_usd:.6f} |"
                )
            lines.append("")
        else:
            lines.extend(
                [
                    "No LLM model calls were recorded during this run (deterministic/offline mode or 0 calls executed). Token counts and estimated costs are recorded as `0` without invented estimates.",
                    "",
                ]
            )

        if summary.warnings:
            lines.append("## Warnings")
            lines.append("")
            for w in summary.warnings:
                lines.append(f"- {w}")
            lines.append("")

        lines.extend(
            [
                "## Notes",
                "",
                "- All token counts are recorded directly from actual model API responses (or `0` on local cache hits / offline deterministic runs); no token counts are estimated or invented.",
                "- Estimated USD costs are computed as `(input_tokens / 1,000,000) * input_cost_per_1m + (output_tokens / 1,000,000) * output_cost_per_1m` using configured model pricing.",
                "",
            ]
        )
        return "\n".join(lines)

    def write_usage_report(
        self,
        tracker: TokenTracker,
        output_path: Path | str | None = None,
        *,
        total_requests: int | None = None,
        run_label: str = "Full Dataset Run",
    ) -> Path:
        """Write usage_report.md atomically using UTF-8 with LF line endings."""
        target = (
            Path(output_path)
            if output_path is not None
            else REPO_ROOT / "evaluation" / "usage_report.md"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        content = self.render_usage_report_markdown(
            tracker, total_requests=total_requests, run_label=run_label
        )
        tmp = target.with_suffix(".md.tmp")
        tmp.write_text(content, encoding="utf-8", newline="\n")
        os.replace(tmp, target)
        return target
