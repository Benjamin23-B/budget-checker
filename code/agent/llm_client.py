"""Gemini API structured LLM client with disk caching, bounded retries, and token tracking."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from code.config import GEMINI_API_KEY, GEMINI_MODEL, REPO_ROOT
from code.schemas import ComparisonItem, CreativeRecommendation, EvidenceRef

DEFAULT_PROMPT_VERSION = "planner_v1"
DEFAULT_LLM_CACHE_DIR = REPO_ROOT / ".cache" / "llm_planner"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class PlannerLLMOutput(BaseModel):
    """Structured JSON output expected from the planner LLM."""

    rationale: str
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    proposed_tests: list[ComparisonItem] = Field(default_factory=list)
    additional_evidence_refs: list[EvidenceRef] = Field(default_factory=list)


class LLMCallResult(BaseModel):
    """Result and telemetry from a single planner LLM invocation."""

    output: Optional[PlannerLLMOutput] = None
    used_live_llm: bool = False
    cache_hit: bool = False
    model_name: str
    prompt_version: str
    cache_key: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    attempts: int = 0
    error: Optional[str] = None


def load_prompt_template(prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Load a versioned system prompt from ``code/agent/prompts/<version>.txt``."""
    prompt_path = PROMPTS_DIR / f"{prompt_version}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def compute_cache_key(
    input_payload: dict[str, Any],
    prompt_version: str,
    model_name: str,
) -> str:
    """Compute a deterministic SHA-256 cache key from payload, prompt version, and model."""
    canonical = json.dumps(
        {
            "input_payload": input_payload,
            "prompt_version": prompt_version,
            "model": model_name,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_token_counts(response: Any) -> tuple[int, int, int]:
    """Safely extract (input_tokens, output_tokens, total_tokens) from a Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(usage, "total_token_count", 0) or (input_tokens + output_tokens))
    return input_tokens, output_tokens, total_tokens


class GeminiPlannerClient:
    """Structured Gemini client with disk cache, bounded retries, and deterministic fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        cache_dir: Optional[Path] = None,
        max_retries: int = 2,
        token_tracker: Optional[Any] = None,
        live_llm: bool = True,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", GEMINI_API_KEY)
        resolved_model = (
            model_name
            if model_name is not None
            else (os.getenv("GEMINI_MODEL", GEMINI_MODEL) or "gemini-2.5-flash")
        )
        self.api_key: str = (resolved_key or "").strip()
        self.model_name: str = resolved_model.strip() or "gemini-2.5-flash"
        self.prompt_version: str = prompt_version
        self.cache_dir: Path = cache_dir or DEFAULT_LLM_CACHE_DIR
        self.max_retries: int = max(0, min(max_retries, 2))
        self.token_tracker = token_tracker
        self.live_llm: bool = live_llm
        self._system_prompt: Optional[str] = None

    @property
    def is_live_enabled(self) -> bool:
        """Return True only when live LLM mode is requested and an API key is configured."""
        return bool(self.live_llm and self.api_key)

    def _get_system_prompt(self) -> str:
        if self._system_prompt is None:
            self._system_prompt = load_prompt_template(self.prompt_version)
        return self._system_prompt

    def _read_cache(self, cache_key: str) -> Optional[PlannerLLMOutput]:
        cache_file = self.cache_dir / f"{cache_key}.json"
        if not cache_file.exists():
            return None
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            output_data = raw.get("output")
            if output_data is None:
                return None
            return PlannerLLMOutput.model_validate(output_data)
        except Exception:
            return None

    def _write_cache(self, cache_key: str, output: PlannerLLMOutput) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{cache_key}.json"
        payload = {
            "cache_key": cache_key,
            "model_name": self.model_name,
            "prompt_version": self.prompt_version,
            "output": output.model_dump(mode="json"),
        }
        cache_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _report_to_tracker(
        self,
        *,
        case_id: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        latency_sec: float,
        cache_hit: bool,
        error: Optional[str] = None,
    ) -> None:
        if self.token_tracker is None:
            return
        if hasattr(self.token_tracker, "record_call"):
            self.token_tracker.record_call(
                case_id=case_id,
                provider="google",
                model_name=self.model_name,
                call_count=0 if cache_hit else 1,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency_sec=latency_sec,
                cache_hit=cache_hit,
                error=error,
                purpose="planner_synthesis",
                prompt_version=self.prompt_version,
            )

    @staticmethod
    def _clean_gemini_schema(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: GeminiPlannerClient._clean_gemini_schema(v)
                for k, v in obj.items()
                if k not in {"additionalProperties", "$schema"}
            }
        if isinstance(obj, list):
            return [GeminiPlannerClient._clean_gemini_schema(item) for item in obj]
        return obj

    def _invoke_gemini(self, user_prompt: str, system_prompt: str) -> tuple[PlannerLLMOutput, int, int, int]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        clean_schema = self._clean_gemini_schema(PlannerLLMOutput.model_json_schema())
        response = client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=clean_schema,
                temperature=0.1,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("Empty response text from Gemini API")
        parsed = PlannerLLMOutput.model_validate_json(text)
        in_tok, out_tok, tot_tok = _extract_token_counts(response)
        return parsed, in_tok, out_tok, tot_tok

    def generate_plan_synthesis(
        self,
        case_id: str,
        input_payload: dict[str, Any],
    ) -> LLMCallResult:
        """Synthesize rationale, creative proposals, and test proposals from deterministic facts.

        When ``live_llm=False`` or ``GEMINI_API_KEY`` is unset, returns a clean
        deterministic-mode result with ``used_live_llm=False`` and 0 LLM calls recorded.
        """
        if not self.is_live_enabled:
            return LLMCallResult(
                output=None,
                used_live_llm=False,
                cache_hit=False,
                model_name=self.model_name,
                prompt_version=self.prompt_version,
                attempts=0,
            )

        cache_key = compute_cache_key(input_payload, self.prompt_version, self.model_name)
        cached = self._read_cache(cache_key)
        if cached is not None:
            self._report_to_tracker(
                case_id=case_id,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                latency_sec=0.0,
                cache_hit=True,
                error=None,
            )
            return LLMCallResult(
                output=cached,
                used_live_llm=False,
                cache_hit=True,
                model_name=self.model_name,
                prompt_version=self.prompt_version,
                cache_key=cache_key,
                attempts=0,
            )

        system_prompt = self._get_system_prompt()
        user_prompt = json.dumps(input_payload, ensure_ascii=False, default=str)

        last_error: Optional[str] = None
        total_attempts = 1 + self.max_retries
        start_time = time.perf_counter()

        for attempt in range(1, total_attempts + 1):
            try:
                parsed, in_tok, out_tok, tot_tok = self._invoke_gemini(user_prompt, system_prompt)
                latency_sec = round(time.perf_counter() - start_time, 4)
                self._write_cache(cache_key, parsed)
                self._report_to_tracker(
                    case_id=case_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    latency_sec=latency_sec,
                    cache_hit=False,
                    error=None,
                )
                return LLMCallResult(
                    output=parsed,
                    used_live_llm=True,
                    cache_hit=False,
                    model_name=self.model_name,
                    prompt_version=self.prompt_version,
                    cache_key=cache_key,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    latency_sec=latency_sec,
                    attempts=attempt,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                err_str = str(exc)
                if attempt < total_attempts:
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        time.sleep(15.0 * attempt)
                    else:
                        time.sleep(0.5 * attempt)

        latency_sec = round(time.perf_counter() - start_time, 4)
        self._report_to_tracker(
            case_id=case_id,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            latency_sec=latency_sec,
            cache_hit=False,
            error=last_error,
        )
        return LLMCallResult(
            output=None,
            used_live_llm=True,
            cache_hit=False,
            model_name=self.model_name,
            prompt_version=self.prompt_version,
            cache_key=cache_key,
            latency_sec=latency_sec,
            attempts=total_attempts,
            error=last_error,
        )
