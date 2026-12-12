"""CLI entrypoint for running Phase 9 independent evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.config import REPO_ROOT
from code.evaluator.run_evaluation import run_evaluation
from code.ingestion import load_marketing_requests, load_sample_marketing_requests


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="code/evaluation/main.py",
        description="Run Phase 9 independent evaluation on generated output CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output.csv",
        help="Path to generated output CSV.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO_ROOT / "code" / "evaluation" / "evaluation.md",
        help="Path to write evaluation markdown report.",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        default=False,
        help="Evaluate against sample_marketing_requests.csv.",
    )
    args = parser.parse_args(argv)

    requests = load_sample_marketing_requests() if args.samples else load_marketing_requests()
    report = run_evaluation(
        output_path=args.output,
        requests=requests,
        report_path=args.report,
    )
    print(
        f"Evaluation {report.overall_status}: "
        f"{report.passed_count} passed, {report.warning_count} warnings, {report.failed_count} failed "
        f"(total={report.total_cases})."
    )
    print(f"Wrote evaluation report: {args.report}")
    return 0 if report.overall_status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
