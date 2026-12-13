"""Per-call and per-case LLM token, latency, cache, and error tracking."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class LLMCallRecord(BaseModel):
    """Single LLM invocation record (or local cache hit)."""

    case_id: str
    provider: str = "google"
    model_name: str
    call_count: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: Optional[int] = None
    latency_sec: float = 0.0
    cache_hit: bool = False
    error: Optional[str] = None
    purpose: Optional[str] = None
    prompt_version: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @model_validator(mode="after")
    def _validate_and_fill_totals(self) -> "LLMCallRecord":
        if self.call_count < 0:
            raise ValueError("call_count must be non-negative")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must be non-negative")
        if self.latency_sec < 0:
            raise ValueError("latency_sec must be non-negative")
        if self.total_tokens is None:
            self.total_tokens = self.input_tokens + self.output_tokens
        elif self.total_tokens < 0:
            raise ValueError("total_tokens must be non-negative")
        return self


class CaseTokenSummary(BaseModel):
    """Aggregated token/latency/error metrics for a single case_id."""

    case_id: str
    provider: str = ""
    model_name: str = ""
    providers: list[str] = Field(default_factory=list)
    model_names: list[str] = Field(default_factory=list)
    call_count: int = 0
    cache_hits: int = 0
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    errors: list[str] = Field(default_factory=list)


class ModelTokenSummary(BaseModel):
    """Aggregated token/latency/error metrics for a (provider, model_name) pair."""

    provider: str
    model_name: str
    call_count: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    error_count: int = 0
    errors: list[str] = Field(default_factory=list)


class TokenTracker:
    """Thread-safe recorder for LLM calls, tokens, latency, cache hits, and errors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[LLMCallRecord] = []
        self._registered_cases: list[str] = []
        self._registered_case_set: set[str] = set()

    def register_case(self, case_id: str) -> None:
        """Register a processed case_id even if it made 0 LLM calls."""
        with self._lock:
            if case_id not in self._registered_case_set:
                self._registered_case_set.add(case_id)
                self._registered_cases.append(case_id)

    def record(self, call: LLMCallRecord) -> LLMCallRecord:
        """Record a validated LLMCallRecord."""
        with self._lock:
            self._calls.append(call)
            if call.case_id not in self._registered_case_set:
                self._registered_case_set.add(call.case_id)
                self._registered_cases.append(call.case_id)
        return call

    def record_call(
        self,
        *,
        case_id: str,
        model_name: str,
        provider: str = "google",
        call_count: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int | None = None,
        latency_sec: float = 0.0,
        cache_hit: bool = False,
        error: str | None = None,
        purpose: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMCallRecord:
        """Create and record an LLMCallRecord from keyword arguments."""
        rec = LLMCallRecord(
            case_id=case_id,
            provider=provider,
            model_name=model_name,
            call_count=call_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_sec=latency_sec,
            cache_hit=cache_hit,
            error=error,
            purpose=purpose,
            prompt_version=prompt_version,
        )
        return self.record(rec)

    def get_calls(self, case_id: str | None = None) -> list[LLMCallRecord]:
        """Return recorded calls, optionally filtered to one case_id."""
        with self._lock:
            if case_id is None:
                return list(self._calls)
            return [c for c in self._calls if c.case_id == case_id]

    def get_case_ids(self) -> list[str]:
        """Return all registered or observed case_ids in insertion order."""
        with self._lock:
            return list(self._registered_cases)

    @staticmethod
    def _summarize_case_calls(
        case_id: str, calls: list[LLMCallRecord]
    ) -> CaseTokenSummary:
        providers: list[str] = []
        models: list[str] = []
        errors: list[str] = []
        call_count = 0
        cache_hits = 0
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0
        latency_sec = 0.0

        for c in calls:
            if c.provider not in providers:
                providers.append(c.provider)
            if c.model_name not in models:
                models.append(c.model_name)
            call_count += c.call_count
            if c.cache_hit:
                cache_hits += max(1, c.call_count)
            input_tokens += c.input_tokens
            output_tokens += c.output_tokens
            total_tokens += c.total_tokens if c.total_tokens is not None else (c.input_tokens + c.output_tokens)
            latency_sec += c.latency_sec
            if c.error:
                errors.append(c.error)

        return CaseTokenSummary(
            case_id=case_id,
            provider=", ".join(providers),
            model_name=", ".join(models),
            providers=providers,
            model_names=models,
            call_count=call_count,
            cache_hits=cache_hits,
            cache_hit=bool(calls) and cache_hits == call_count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_sec=round(latency_sec, 6),
            errors=errors,
        )

    def get_case_summary(self, case_id: str) -> CaseTokenSummary:
        """Return aggregated token metrics for a single case_id."""
        calls = self.get_calls(case_id)
        return self._summarize_case_calls(case_id, calls)

    def get_all_case_summaries(self) -> dict[str, CaseTokenSummary]:
        """Return per-case summaries keyed by case_id."""
        with self._lock:
            grouped: dict[str, list[LLMCallRecord]] = {
                cid: [] for cid in self._registered_cases
            }
            for c in self._calls:
                grouped.setdefault(c.case_id, []).append(c)
        return {
            cid: self._summarize_case_calls(cid, calls)
            for cid, calls in grouped.items()
        }

    def get_model_summaries(self) -> list[ModelTokenSummary]:
        """Return per-(provider, model_name) aggregated token metrics."""
        with self._lock:
            calls_snapshot = list(self._calls)

        buckets: dict[tuple[str, str], list[LLMCallRecord]] = {}
        for c in calls_snapshot:
            buckets.setdefault((c.provider, c.model_name), []).append(c)

        summaries: list[ModelTokenSummary] = []
        for (provider, model_name), group in sorted(buckets.items()):
            errors = [c.error for c in group if c.error]
            summaries.append(
                ModelTokenSummary(
                    provider=provider,
                    model_name=model_name,
                    call_count=sum(c.call_count for c in group),
                    cache_hits=sum(max(1, c.call_count) for c in group if c.cache_hit),
                    input_tokens=sum(c.input_tokens for c in group),
                    output_tokens=sum(c.output_tokens for c in group),
                    total_tokens=sum(
                        c.total_tokens
                        if c.total_tokens is not None
                        else (c.input_tokens + c.output_tokens)
                        for c in group
                    ),
                    latency_sec=round(sum(c.latency_sec for c in group), 6),
                    error_count=len(errors),
                    errors=errors,
                )
            )
        return summaries

    def get_totals(self) -> dict[str, Any]:
        """Return overall totals across all recorded calls and cases."""
        with self._lock:
            calls_snapshot = list(self._calls)
            case_count = len(self._registered_cases)

        return {
            "case_count": case_count,
            "call_count": sum(c.call_count for c in calls_snapshot),
            "cache_hits": sum(max(1, c.call_count) for c in calls_snapshot if c.cache_hit),
            "input_tokens": sum(c.input_tokens for c in calls_snapshot),
            "output_tokens": sum(c.output_tokens for c in calls_snapshot),
            "total_tokens": sum(
                c.total_tokens
                if c.total_tokens is not None
                else (c.input_tokens + c.output_tokens)
                for c in calls_snapshot
            ),
            "latency_sec": round(sum(c.latency_sec for c in calls_snapshot), 6),
            "error_count": sum(1 for c in calls_snapshot if c.error),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize tracker state to a JSON-compatible dictionary."""
        with self._lock:
            return {
                "registered_cases": list(self._registered_cases),
                "calls": [c.model_dump(mode="json") for c in self._calls],
            }

    def save_json(self, path: Path | str) -> Path:
        """Atomically persist tracker state to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(tmp, target)
        return target

    @classmethod
    def load_json(cls, path: Path | str) -> "TokenTracker":
        """Load tracker state from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tracker = cls()
        for cid in data.get("registered_cases", []):
            tracker.register_case(cid)
        for raw in data.get("calls", []):
            tracker.record(LLMCallRecord.model_validate(raw))
        return tracker
