"""CLI entrypoint for data inspection, validation, agent execution, evaluation, and packaging."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.agent.orchestrator import CampaignOrchestrator
from code.config import (
    DB_PATHS,
    MARKETING_REQUESTS_CSV,
    REPO_ROOT,
    SAMPLE_MARKETING_REQUESTS_CSV,
)
from code.evaluator.run_evaluation import run_evaluation
from code.ingestion import (
    load_campaign_briefs,
    load_marketing_requests,
    load_requests_csv,
    load_sample_marketing_requests,
    validate_marketing_requests,
    validate_sample_marketing_requests,
)
from code.observability import CostTracker, TokenTracker, TraceLogger
from code.output import validate_output_csv, write_output_csv

_EXCLUDE_DIR_NAMES = frozenset(
    {"__pycache__", ".venv", ".pytest_cache", ".mypy_cache", ".cache", "node_modules"}
)


def cmd_inspect_data() -> int:
    """Inspect dataset CSVs, campaign briefs, and SQLite databases."""
    scored = load_marketing_requests()
    samples = load_sample_marketing_requests()
    briefs = load_campaign_briefs()
    print(f"Scored marketing requests: {len(scored)} ({MARKETING_REQUESTS_CSV})")
    print(f"Sample marketing requests: {len(samples)} ({SAMPLE_MARKETING_REQUESTS_CSV})")
    print(f"Campaign briefs loaded:    {len(briefs)}")
    for name, path in DB_PATHS.items():
        status = "OK" if path.is_file() else "MISSING"
        print(f"  DB {name:24s}: {status} ({path.name})")
    return 0


def cmd_validate_data() -> int:
    """Validate scored and sample marketing request CSVs."""
    scored_res = validate_marketing_requests()
    sample_res = validate_sample_marketing_requests()
    print(
        f"Scored requests validation: valid={scored_res.is_valid}, "
        f"rows={scored_res.row_count}, errors={len(scored_res.errors)}"
    )
    for err in scored_res.errors[:10]:
        print(f"  ERROR: {err}")
    print(
        f"Sample requests validation: valid={sample_res.is_valid}, "
        f"rows={sample_res.row_count}, errors={len(sample_res.errors)}"
    )
    for err in sample_res.errors[:10]:
        print(f"  ERROR: {err}")
    return 0 if (scored_res.is_valid and sample_res.is_valid) else 1


def _run_requests(
    *,
    requests_loader,
    output_path: Path,
    live_llm: bool,
    live_vision: bool,
    traces_dir: Optional[Path] = None,
    usage_report_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> int:
    requests = requests_loader()
    if limit is not None and limit > 0:
        requests = requests[:limit]

    token_tracker = TokenTracker()
    trace_logger = TraceLogger(traces_dir=traces_dir)
    orchestrator = CampaignOrchestrator(
        trace_logger=trace_logger,
        token_tracker=token_tracker,
        live_llm=live_llm,
        live_vision=live_vision,
    )
    batch_result = orchestrator.run_batch(requests)
    write_output_csv(batch_result.outputs, output_path)

    val_result = validate_output_csv(
        output_path,
        expected_row_count=len(requests),
        requests=requests,
    )

    cost_tracker = CostTracker()
    report_target = usage_report_path or (REPO_ROOT / "code" / "evaluation" / "usage_report.md")
    cost_tracker.write_usage_report(
        token_tracker,
        report_target,
        total_requests=len(requests),
    )

    print(
        f"Processed {batch_result.succeeded_count}/{batch_result.total_requests} requests "
        f"(failed={batch_result.failed_count})."
    )
    print(f"Wrote output CSV: {output_path}")
    print(f"Output CSV valid: {val_result.is_valid} (errors={len(val_result.errors)})")
    for err in val_result.errors[:10]:
        print(f"  VALIDATION ERROR: {err}")
    print(f"Wrote usage report: {report_target}")

    return 0 if (batch_result.failed_count == 0 and val_result.is_valid) else 1


def cmd_evaluate(
    output_path: Path,
    requests_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
) -> int:
    """Run independent Phase 9 evaluation on generated output.csv and write evaluation.md."""
    resolved_report = report_path or (REPO_ROOT / "code" / "evaluation" / "evaluation.md")
    requests = load_requests_csv(requests_path) if requests_path is not None else None
    report = run_evaluation(
        output_path=output_path,
        requests=requests,
        report_path=resolved_report,
    )
    traces_dir = REPO_ROOT / "traces"
    trace_count = len(list(traces_dir.glob("*.json"))) if traces_dir.is_dir() else 0
    print(f"Output CSV: {output_path}")
    print(
        f"Evaluation {report.overall_status}: "
        f"{report.passed_count} passed, {report.warning_count} warnings, "
        f"{report.failed_count} failed (total={report.total_cases})."
    )
    for err in report.batch_errors[:10]:
        print(f"  BATCH ERROR: {err}")
    for v in report.verdicts:
        if v.errors:
            print(f"  CASE {v.case_id} ({v.overall_status}): {v.errors[0]}")
    print(f"Wrote evaluation report: {resolved_report}")
    print(f"Traces found in {traces_dir}: {trace_count}")
    return 0 if report.overall_status != "FAIL" else 1


def cmd_package(dest_zip: Path) -> int:
    """Stage clean submission files and package them into code.zip at the repo root."""
    code_dir = REPO_ROOT / "code"
    if not code_dir.is_dir():
        print(f"Code directory not found: {code_dir}")
        return 1

    if dest_zip.exists():
        dest_zip.unlink()
    dest_zip.parent.mkdir(parents=True, exist_ok=True)

    scored_ids: Optional[set[str]] = None
    if MARKETING_REQUESTS_CSV.is_file():
        with MARKETING_REQUESTS_CSV.open("r", encoding="utf-8", newline="") as handle:
            scored_ids = {
                row["case_id"].strip()
                for row in csv.DictReader(handle)
                if row.get("case_id")
            }

    with tempfile.TemporaryDirectory(prefix="submission_stage_") as tmp_dir:
        stage = Path(tmp_dir)

        # 1. Stage runnable code/ (excluding caches, venvs, and .pyc)
        for path in sorted(code_dir.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(code_dir)
            if any(part in _EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            if path.suffix == ".pyc":
                continue
            target = stage / "code" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

        # 2. Stage root-level dependency, env template, and solution README
        for src, arc_rel in (
            (REPO_ROOT / "requirements.txt", Path("requirements.txt")),
            (REPO_ROOT / ".env.example", Path(".env.example")),
            (code_dir / "README.md", Path("README.md")),
            (code_dir / "evaluation" / "evaluation.md", Path("evaluation") / "evaluation.md"),
            (code_dir / "evaluation" / "usage_report.md", Path("evaluation") / "usage_report.md"),
        ):
            if not src.is_file():
                print(f"Required submission file missing: {src}")
                return 1
            target = stage / arc_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)

        # 3. Stage scored traces/
        traces_dir = REPO_ROOT / "traces"
        if not traces_dir.is_dir():
            print(f"Traces directory not found: {traces_dir}")
            return 1
        staged_traces = 0
        for trace_file in sorted(traces_dir.glob("*.json")):
            if scored_ids is not None and trace_file.stem not in scored_ids:
                continue
            target = stage / "traces" / trace_file.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(trace_file, target)
            staged_traces += 1

        # 4. Create fresh code.zip from staged directory
        file_count = 0
        with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(stage.rglob("*")):
                if path.is_dir():
                    continue
                rel = path.relative_to(stage)
                zf.write(path, arcname=str(rel).replace("\\", "/"))
                file_count += 1

    print(f"Packaged {file_count} files ({staged_traces} traces) into {dest_zip}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="code/main.py",
        description="Campaign decision agent CLI.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("inspect-data", help="Inspect dataset files and SQLite DBs.")
    subparsers.add_parser("validate-data", help="Validate marketing request CSVs.")

    for sub_name, default_out in (
        ("run-samples", REPO_ROOT / "sample_output_generated.csv"),
        ("run-all", REPO_ROOT / "output.csv"),
    ):
        sub = subparsers.add_parser(sub_name, help=f"Run agent pipeline ({sub_name}).")
        sub.add_argument("--output", type=Path, default=default_out)
        sub.add_argument("--live-llm", action="store_true", default=False)
        sub.add_argument("--live-vision", action="store_true", default=False)
        sub.add_argument("--limit", type=int, default=None)

    eval_p = subparsers.add_parser("evaluate", help="Evaluate generated output.csv and traces.")
    eval_p.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    eval_p.add_argument("--requests", type=Path, default=None)

    pkg_p = subparsers.add_parser("package", help="Create code.zip from code/.")
    pkg_p.add_argument("--dest", type=Path, default=REPO_ROOT / "code.zip")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "run-all"

    if command == "inspect-data":
        return cmd_inspect_data()
    if command == "validate-data":
        return cmd_validate_data()
    if command == "run-samples":
        return _run_requests(
            requests_loader=load_sample_marketing_requests,
            output_path=getattr(args, "output", REPO_ROOT / "sample_output_generated.csv"),
            live_llm=getattr(args, "live_llm", False),
            live_vision=getattr(args, "live_vision", False),
            limit=getattr(args, "limit", None),
        )
    if command == "run-all":
        return _run_requests(
            requests_loader=load_marketing_requests,
            output_path=getattr(args, "output", REPO_ROOT / "output.csv"),
            live_llm=getattr(args, "live_llm", False),
            live_vision=getattr(args, "live_vision", False),
            limit=getattr(args, "limit", None),
        )
    if command == "evaluate":
        return cmd_evaluate(
            getattr(args, "output", REPO_ROOT / "output.csv"),
            requests_path=getattr(args, "requests", None),
        )
    if command == "package":
        return cmd_package(getattr(args, "dest", REPO_ROOT / "code.zip"))

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
