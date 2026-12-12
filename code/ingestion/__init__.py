"""CSV ingestion and data validation package for marketing requests, outputs, and briefs."""

from code.ingestion.csv_loader import (
    load_campaign_brief,
    load_campaign_briefs,
    load_marketing_requests,
    load_requests_csv,
    load_sample_marketing_requests,
    load_sample_outputs,
)
from code.ingestion.data_validator import (
    REQUIRED_REQUEST_COLUMNS,
    VALID_OBJECTIVES,
    VALID_SECONDARY_OPERATORS,
    ValidationResult,
    validate_marketing_requests,
    validate_request_records,
    validate_requests_csv,
    validate_sample_marketing_requests,
)

__all__ = [
    "REQUIRED_REQUEST_COLUMNS",
    "VALID_OBJECTIVES",
    "VALID_SECONDARY_OPERATORS",
    "ValidationResult",
    "load_campaign_brief",
    "load_campaign_briefs",
    "load_marketing_requests",
    "load_requests_csv",
    "load_sample_marketing_requests",
    "load_sample_outputs",
    "validate_marketing_requests",
    "validate_request_records",
    "validate_requests_csv",
    "validate_sample_marketing_requests",
]
