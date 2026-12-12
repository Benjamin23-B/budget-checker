"""Evaluation verdict models and markdown report generation for Phase 9."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field

EvalStatus = Literal["PASS", "WARNING", "FAIL"]


def compute_status(errors: Sequence[str], warnings: Sequence[str]) -> EvalStatus:
    """Return FAIL if any errors exist, WARNING if any warnings exist, else PASS."""
    if errors:
        return "FAIL"
    if warnings:
        return "WARNING"
    return "PASS"


def combine_statuses(statuses: Sequence[EvalStatus]) -> EvalStatus:
    """Combine multiple dimension statuses into an overall status."""
    if any(s == "FAIL" for s in statuses):
        return "FAIL"
    if any(s == "WARNING" for s in statuses):
        return "WARNING"
    return "PASS"


class DimensionEvalResult(BaseModel):
    """Result from a single independent evaluator dimension."""

    status: EvalStatus
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CaseVerdict(BaseModel):
    """Per-case independent evaluation verdict across all 5 dimensions."""

    case_id: str
    evidence_status: EvalStatus
    reasoning_status: EvalStatus
    decision_status: EvalStatus
    creative_status: EvalStatus
    output_status: EvalStatus
    overall_status: EvalStatus
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Batch evaluation report across all evaluated cases."""

    output_path: str
    total_cases: int
    passed_count: int
    warning_count: int
    failed_count: int
    overall_status: EvalStatus
    batch_errors: list[str] = Field(default_factory=list)
    batch_warnings: list[str] = Field(default_factory=list)
    verdicts: list[CaseVerdict] = Field(default_factory=list)


def render_evaluation_markdown(report: EvaluationReport) -> str:
    """Render an ``EvaluationReport`` as a structured markdown report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# Independent Evaluation Report",
        "",
        f"- **Generated:** {generated_at}",
        f"- **Output CSV:** `{report.output_path}`",
        f"- **Overall Status:** **{report.overall_status}**",
        f"- **Total Cases:** {report.total_cases}",
        f"- **Passed:** {report.passed_count}",
        f"- **Warnings:** {report.warning_count}",
        f"- **Failed:** {report.failed_count}",
        "",
    ]

    if report.batch_errors:
        lines.append("## Batch Errors")
        lines.append("")
        for err in report.batch_errors:
            lines.append(f"- **ERROR:** {err}")
        lines.append("")

    if report.batch_warnings:
        lines.append("## Batch Warnings")
        lines.append("")
        for warn in report.batch_warnings:
            lines.append(f"- **WARNING:** {warn}")
        lines.append("")

    lines.append("## Per-Case Verdicts")
    lines.append("")
    lines.append(
        "| Case ID | Evidence | Reasoning | Decision | Creative | Output | Overall | Errors | Warnings |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---:|---:|"
    )
    for v in report.verdicts:
        lines.append(
            f"| `{v.case_id}` | {v.evidence_status} | {v.reasoning_status} | "
            f"{v.decision_status} | {v.creative_status} | {v.output_status} | "
            f"**{v.overall_status}** | {len(v.errors)} | {len(v.warnings)} |"
        )
    lines.append("")

    flagged = [v for v in report.verdicts if v.errors or v.warnings]
    if flagged:
        lines.append("## Detailed Findings")
        lines.append("")
        for v in flagged:
            lines.append(f"### `{v.case_id}` ({v.overall_status})")
            lines.append("")
            for err in v.errors:
                lines.append(f"- **ERROR:** {err}")
            for warn in v.warnings:
                lines.append(f"- **WARNING:** {warn}")
            lines.append("")
    else:
        lines.append("## Detailed Findings")
        lines.append("")
        lines.append("All cases passed all independent evaluation checks with zero errors or warnings.")
        lines.append("")

    return "\n".join(lines)


def write_evaluation_markdown(report: EvaluationReport, dest_path: Path) -> Path:
    """Write rendered markdown report to *dest_path*."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(render_evaluation_markdown(report), encoding="utf-8")
    return dest_path
