"""Per-case JSON trace logging for auditability and debugging."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from code.config import REPO_ROOT

# Keys that are safe token-count metrics even though they contain "token"
_SAFE_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_tokens",
        "prompt_tokens",
        "completion_tokens",
        "token_count",
        "tokens",
    }
)

# Substrings in dict keys that indicate sensitive credentials/secrets
_SECRET_KEY_PATTERNS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "private_key",
    "credential",
    "authorization",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer",
    "gemini_api_key",
)

# Regexes for common credential string shapes (e.g., Google AIza keys, sk- keys)
_SECRET_VALUE_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,}|Bearer\s+[0-9A-Za-z\-_\.]{16,})"
)


def _is_secret_key(key: str) -> bool:
    """Return True if a dictionary key looks like a credential or secret."""
    lowered = key.strip().lower()
    if lowered in _SAFE_TOKEN_KEYS:
        return False
    return any(pattern in lowered for pattern in _SECRET_KEY_PATTERNS)


def sanitize_metadata(value: Any) -> Any:
    """Recursively redact secrets/API keys from metadata structures."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_secret_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_metadata(v)
        return sanitized
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub("[REDACTED]", value)
    return value


class EvidenceTraceSummary(BaseModel):
    """Retrieved evidence IDs and cutoff decisions for a case."""

    available_ids: list[str] = Field(default_factory=list)
    excluded_after_cutoff_ids: list[str] = Field(default_factory=list)
    pending_ids: list[str] = Field(default_factory=list)
    cutoff_decisions: list[dict[str, Any]] = Field(default_factory=list)


class CaseTrace(BaseModel):
    """Complete structured trace for a single marketing request case."""

    case_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    request_input: dict[str, Any] = Field(default_factory=dict)
    retrieved_evidence: EvidenceTraceSummary | dict[str, Any] = Field(
        default_factory=EvidenceTraceSummary
    )
    calculated_metrics: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    constraint_results: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    comparisons: list[dict[str, Any]] | dict[str, Any] = Field(default_factory=list)
    creative_findings: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    experiment_findings: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    optimizer_candidates: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    optimizer_allocations: list[dict[str, Any]] | dict[str, Any] = Field(
        default_factory=list
    )
    final_plan: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    duration_sec: Optional[float] = None
    error: Optional[str] = None


class TraceLogger:
    """Writes and reads per-case JSON traces under traces/<case_id>.json."""

    def __init__(self, traces_dir: Path | str | None = None) -> None:
        self.traces_dir: Path = (
            Path(traces_dir) if traces_dir is not None else REPO_ROOT / "traces"
        )

    def trace_path(self, case_id: str) -> Path:
        """Return the safe output path for a given case_id."""
        clean_id = re.sub(r"[^A-Za-z0-9._-]", "_", case_id.strip())
        if not clean_id:
            raise ValueError("case_id must not be empty")
        return self.traces_dir / f"{clean_id}.json"

    def save_trace(self, trace: CaseTrace | dict[str, Any]) -> Path:
        """Sanitize and atomically write a case trace to traces/<case_id>.json."""
        model = trace if isinstance(trace, CaseTrace) else CaseTrace.model_validate(trace)
        payload = model.model_dump(mode="json")
        # Ensure no secrets leak via LLM metadata or request context
        payload["llm_calls"] = sanitize_metadata(payload.get("llm_calls", []))
        payload["request_input"] = sanitize_metadata(payload.get("request_input", {}))

        target_path = self.trace_path(model.case_id)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".json.tmp")
        serialized = json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        tmp_path.write_text(serialized + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp_path, target_path)
        return target_path

    def log_case(
        self,
        case_id: str,
        *,
        request_input: dict[str, Any] | None = None,
        retrieved_evidence: EvidenceTraceSummary | dict[str, Any] | None = None,
        calculated_metrics: list[dict[str, Any]] | dict[str, Any] | None = None,
        constraint_results: list[dict[str, Any]] | dict[str, Any] | None = None,
        comparisons: list[dict[str, Any]] | dict[str, Any] | None = None,
        creative_findings: list[dict[str, Any]] | dict[str, Any] | None = None,
        experiment_findings: list[dict[str, Any]] | dict[str, Any] | None = None,
        llm_calls: list[dict[str, Any]] | None = None,
        optimizer_candidates: list[dict[str, Any]] | dict[str, Any] | None = None,
        optimizer_allocations: list[dict[str, Any]] | dict[str, Any] | None = None,
        final_plan: dict[str, Any] | None = None,
        validation_errors: list[str] | None = None,
        validation_warnings: list[str] | None = None,
        duration_sec: float | None = None,
        error: str | None = None,
    ) -> Path:
        """Build a CaseTrace from keyword fields and save it to disk."""
        trace = CaseTrace(
            case_id=case_id,
            request_input=request_input or {},
            retrieved_evidence=retrieved_evidence or EvidenceTraceSummary(),
            calculated_metrics=calculated_metrics if calculated_metrics is not None else [],
            constraint_results=constraint_results if constraint_results is not None else [],
            comparisons=comparisons if comparisons is not None else [],
            creative_findings=creative_findings if creative_findings is not None else [],
            experiment_findings=experiment_findings if experiment_findings is not None else [],
            llm_calls=llm_calls or [],
            optimizer_candidates=optimizer_candidates if optimizer_candidates is not None else [],
            optimizer_allocations=optimizer_allocations if optimizer_allocations is not None else [],
            final_plan=final_plan or {},
            validation_errors=validation_errors or [],
            validation_warnings=validation_warnings or [],
            duration_sec=duration_sec,
            error=error,
        )
        return self.save_trace(trace)

    def load_trace(self, case_id: str) -> CaseTrace:
        """Load and validate a previously saved case trace."""
        path = self.trace_path(case_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        return CaseTrace.model_validate(data)

    def list_traces(self) -> list[Path]:
        """Return sorted list of saved trace JSON files."""
        if not self.traces_dir.exists():
            return []
        return sorted(self.traces_dir.glob("*.json"))
