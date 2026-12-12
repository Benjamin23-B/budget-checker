"""Project configuration, paths, and environment loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env in repo root if present
load_dotenv(REPO_ROOT / ".env")

DATASET_DIR: Path = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"

MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV: Path = DATASET_DIR / "sample_output.csv"
OUTPUT_TEMPLATE_CSV: Path = DATASET_DIR / "output.csv"

# SQLite database paths
CASE_SCOPES_DB: Path = DATASET_DIR / "case_scopes.sqlite"
ADS_DB: Path = DATASET_DIR / "ads.sqlite"
DELIVERY_REPORT_DB: Path = DATASET_DIR / "delivery_report.sqlite"
OUTCOME_REPORTS_DB: Path = DATASET_DIR / "outcome_reports.sqlite"
SECONDARY_REPORTS_DB: Path = DATASET_DIR / "secondary_reports.sqlite"
AD_LIMITS_DB: Path = DATASET_DIR / "ad_limits.sqlite"
AB_TESTS_DB: Path = DATASET_DIR / "ab_tests.sqlite"
VIDEO_SEGMENT_METRICS_DB: Path = DATASET_DIR / "video_segment_metrics.sqlite"

DB_PATHS: dict[str, Path] = {
    "case_scopes": CASE_SCOPES_DB,
    "ads": ADS_DB,
    "delivery_report": DELIVERY_REPORT_DB,
    "outcome_reports": OUTCOME_REPORTS_DB,
    "secondary_reports": SECONDARY_REPORTS_DB,
    "ad_limits": AD_LIMITS_DB,
    "ab_tests": AB_TESTS_DB,
    "video_segment_metrics": VIDEO_SEGMENT_METRICS_DB,
}

# LLM configuration
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
