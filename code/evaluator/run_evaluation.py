"""End-to-end independent evaluation runner for Phase 9."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Optional, Sequence

from code.config import REPO_ROOT
from code.evaluator.creative_evaluator import evaluate_creative
from code.evaluator.decision_evaluator import evaluate_decision
from code.evaluator.evaluation_report import (
    CaseVerdict,
    DimensionEvalResult,
    EvaluationReport,
    combine_statuses,
    write_evaluation_markdown,
)
from code.evaluator.evidence_evaluator import evaluate_evidence
from code.evaluator.output_evaluator import evaluate_batch_output, evaluate_case_output
from code.evaluator.reasoning_evaluator import evaluate_reasoning
from code.ingestion import load_marketing_requests, load_sample_marketing_requests
from code.schemas import CaseOutput, MarketingRequest


def _read_case_outputs_from_csv(csv_path: Path) -> tuple[list[CaseOutput], dict[str, list[str]]]:
    """Parse rows from an output CSV into ``CaseOutput`` models, collecting per-row parse errors."""
    outputs: list[CaseOutput] = []
    parse_errors: dict[str, list[str]] = {}

    if not csv_path.is_file():
        return outputs, parse_errors

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_idx, raw_row in enumerate(reader, start=1):
            case_id = (raw_row.get("case_id") or f"row_{row_idx}").strip()
            try:
                unallocated = float((raw_row.get("unallocated_budget_usd") or "").strip())
                case_output = CaseOutput.model_validate(
                    {
                        "case_id": case_id,
                        "allocations_json": json.loads(raw_row.get("allocations_json") or "[]"),
                        "unallocated_budget_usd": unallocated,
                        "decision_metrics_json": json.loads(
                            raw_row.get("decision_metrics_json") or "[]"
                        ),
                        "creative_recommendations_json": json.loads(
                            raw_row.get("creative_recommendations_json") or "[]"
                        ),
                        "comparisons_json": json.loads(raw_row.get("comparisons_json") or "[]"),
                        "evidence_refs_json": json.loads(raw_row.get("evidence_refs_json") or "[]"),
                        "rationale": raw_row.get("rationale") or "",
                    }
                )
                outputs.append(case_output)
            except Exception as exc:
                parse_errors.setdefault(case_id, []).append(
                    f"Failed to parse CSV row {row_idx} into CaseOutput: {exc}"
                )

    return outputs, parse_errors


def _resolve_requests(
    output_path: Path,
    outputs: Sequence[CaseOutput],
    requests: Optional[Sequence[MarketingRequest]],
) -> list[MarketingRequest]:
    if requests is not None:
        return list(requests)

    scored = load_marketing_requests()
    scored_ids = {r.case_id for r in scored}
    output_ids = {o.case_id for o in outputs}
    if output_ids and not (output_ids & scored_ids):
        samples = load_sample_marketing_requests()
        sample_ids = {r.case_id for r in samples}
        if output_ids & sample_ids:
            return samples
    return scored


def evaluate_single_case(
    request: MarketingRequest,
    output: CaseOutput,
) -> CaseVerdict:
    """Run all 5 independent evaluators on a single (request, output) pair."""
    ev_res = evaluate_evidence(request, output)
    rs_res = evaluate_reasoning(request, output)
    dc_res = evaluate_decision(request, output)
    cr_res = evaluate_creative(request, output)
    out_res = evaluate_case_output(output, request=request)

    all_errors: list[str] = []
    all_warnings: list[str] = []
    for dim_name, res in (
        ("evidence", ev_res),
        ("reasoning", rs_res),
        ("decision", dc_res),
        ("creative", cr_res),
        ("output", out_res),
    ):
        all_errors.extend(f"[{dim_name}] {err}" for err in res.errors)
        all_warnings.extend(f"[{dim_name}] {warn}" for warn in res.warnings)

    overall = combine_statuses(
        [
            ev_res.status,
            rs_res.status,
            dc_res.status,
            cr_res.status,
            out_res.status,
        ]
    )

    return CaseVerdict(
        case_id=request.case_id,
        evidence_status=ev_res.status,
        reasoning_status=rs_res.status,
        decision_status=dc_res.status,
        creative_status=cr_res.status,
        output_status=out_res.status,
        overall_status=overall,
        errors=all_errors,
        warnings=all_warnings,
    )


def run_evaluation(
    output_path: Path = REPO_ROOT / "output.csv",
    *,
    requests: Optional[Sequence[MarketingRequest]] = None,
    report_path: Optional[Path] = REPO_ROOT / "code" / "evaluation" / "evaluation.md",
) -> EvaluationReport:
    """Run independent Phase 9 evaluation on *output_path* and write ``evaluation.md``."""
    resolved_output = Path(output_path)
    outputs, parse_errors = _read_case_outputs_from_csv(resolved_output)
    resolved_requests = _resolve_requests(resolved_output, outputs, requests)
    requests_by_id = {r.case_id: r for r in resolved_requests}
    outputs_by_id = {o.case_id: o for o in outputs}

    batch_out = evaluate_batch_output(
        resolved_output,
        requests=resolved_requests,
    )

    verdicts: list[CaseVerdict] = []
    seen_case_ids: set[str] = set()

    for req in resolved_requests:
        seen_case_ids.add(req.case_id)
        if req.case_id in parse_errors:
            errs = [f"[output] {e}" for e in parse_errors[req.case_id]]
            verdicts.append(
                CaseVerdict(
                    case_id=req.case_id,
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    creative_status="FAIL",
                    output_status="FAIL",
                    overall_status="FAIL",
                    errors=errs,
                )
            )
            continue

        out = outputs_by_id.get(req.case_id)
        if out is None:
            verdicts.append(
                CaseVerdict(
                    case_id=req.case_id,
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    creative_status="FAIL",
                    output_status="FAIL",
                    overall_status="FAIL",
                    errors=[f"[output] Missing row for case_id={req.case_id!r} in {resolved_output}."],
                )
            )
            continue

        verdicts.append(evaluate_single_case(req, out))

    for out in outputs:
        if out.case_id not in seen_case_ids:
            verdicts.append(
                CaseVerdict(
                    case_id=out.case_id,
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    creative_status="FAIL",
                    output_status="FAIL",
                    overall_status="FAIL",
                    errors=[f"[output] Unexpected case_id={out.case_id!r} not in requests."],
                )
            )

    passed_count = sum(1 for v in verdicts if v.overall_status == "PASS")
    warning_count = sum(1 for v in verdicts if v.overall_status == "WARNING")
    failed_count = sum(1 for v in verdicts if v.overall_status == "FAIL")

    overall_status = combine_statuses(
        [batch_out.status] + [v.overall_status for v in verdicts]
    )

    report = EvaluationReport(
        output_path=str(resolved_output),
        total_cases=len(verdicts),
        passed_count=passed_count,
        warning_count=warning_count,
        failed_count=failed_count,
        overall_status=overall_status,
        batch_errors=batch_out.errors,
        batch_warnings=batch_out.warnings,
        verdicts=verdicts,
    )

    if report_path is not None:
        write_evaluation_markdown(report, Path(report_path))

    return report
