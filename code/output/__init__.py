"""Output serialization, atomic CSV writing, and output validation."""

from code.output.csv_writer import write_output_csv
from code.output.output_validator import (
    OutputValidationResult,
    validate_output_csv,
)
from code.output.serializer import (
    JSON_OUTPUT_COLUMNS,
    OUTPUT_COLUMNS,
    serialize_case_output,
    serialize_case_outputs,
    serialize_comparison_item,
    to_compact_json,
)

__all__ = [
    "JSON_OUTPUT_COLUMNS",
    "OUTPUT_COLUMNS",
    "OutputValidationResult",
    "serialize_case_output",
    "serialize_case_outputs",
    "serialize_comparison_item",
    "to_compact_json",
    "validate_output_csv",
    "write_output_csv",
]
