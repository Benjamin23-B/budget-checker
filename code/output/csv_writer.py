"""Atomic UTF-8 LF CSV writer for output.csv."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from code.output.serializer import OUTPUT_COLUMNS, serialize_case_output
from code.schemas import CaseOutput


def _prepare_row(row: CaseOutput | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(row, CaseOutput):
        return serialize_case_output(row)

    missing = [col for col in OUTPUT_COLUMNS if col not in row]
    if missing:
        raise ValueError(f"Row is missing required output columns: {', '.join(missing)}")
    extra = [col for col in row if col not in OUTPUT_COLUMNS]
    if extra:
        raise ValueError(f"Row contains unexpected columns: {', '.join(extra)}")
    return {col: row[col] for col in OUTPUT_COLUMNS}


def write_output_csv(
    rows: Sequence[CaseOutput | Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Atomically write ``rows`` to ``output_path`` using UTF-8 and LF line endings."""
    resolved = Path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    prepared_rows = [_prepare_row(row) for row in rows]

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=resolved.parent,
            prefix=f".{resolved.stem}_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(
                handle,
                fieldnames=list(OUTPUT_COLUMNS),
                lineterminator="\n",
                extrasaction="raise",
            )
            writer.writeheader()
            writer.writerows(prepared_rows)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(tmp_path, resolved)
        tmp_path = None
        return resolved
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
