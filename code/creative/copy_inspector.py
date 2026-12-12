"""Deterministic ad copy and CTA inspection and comparison utilities.

Extracts structured textual elements (opening line, opening hook, sentences,
offer/price mentions, CTA, brand, ad_source) from ``AdVariant`` records and
computes concrete text diffs between two variants without inferring
performance effects.
"""

from __future__ import annotations

import difflib
import re
from typing import Optional

from pydantic import BaseModel, Field

from code.schemas import AdVariant

# Currency / price patterns, e.g. "$19.99", "$1,200", "£25", "USD 50", "50 USD"
_PRICE_RE = re.compile(
    r"(?:"
    r"[$£€]\s*\d[\d,]*(?:\.\d{1,2})?"
    r"|\b(?:USD|GBP|EUR|CAD|AUD)\s*\d[\d,]*(?:\.\d{1,2})?\b"
    r"|\b\d[\d,]*(?:\.\d{1,2})?\s*(?:USD|GBP|EUR|CAD|AUD)\b"
    r")",
    re.IGNORECASE,
)

# Promotional / offer patterns
_OFFER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:up\s+to\s+)?\d+(?:\.\d+)?%\s*off\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsave\s+(?:up\s+to\s+)?\d+(?:\.\d+)?%",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:save|get)\s+[$£€]\s*\d[\d,]*(?:\.\d{1,2})?(?:\s+off)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"[$£€]\s*\d[\d,]*(?:\.\d{1,2})?\s+off\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfree\s+(?:gift|kit|trial|shipping|delivery|sample|download|month|day|week|plan|line|case|upgrade|drink|coffee|bar|guide)s?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:first[- ]order\s+offer|buy\s+one\s+get\s+one|bogo|limited[- ]time\s+offer)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpromo\s+code\s+[A-Z0-9_-]+\b",
        re.IGNORECASE,
    ),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


class CopyInspectionResult(BaseModel):
    """Structured factual inspection of an ``AdVariant``'s copy and metadata."""

    ad_id: str
    campaign_id: str
    ad_source: str
    brand: str
    has_copy: bool
    ad_copy: Optional[str] = None
    opening_line: Optional[str] = None
    opening_hook: Optional[str] = None
    sentences: list[str] = Field(default_factory=list)
    cta: Optional[str] = None
    has_cta: bool
    offer_mentions: list[str] = Field(default_factory=list)
    price_mentions: list[str] = Field(default_factory=list)
    word_count: int = 0
    char_count: int = 0
    line_count: int = 0


class TextDiffSummary(BaseModel):
    """Concrete diff for a single creative copy field between two variants."""

    field: str
    baseline_value: Optional[str] = None
    candidate_value: Optional[str] = None
    changed: bool
    unified_diff: list[str] = Field(default_factory=list)
    added_segments: list[str] = Field(default_factory=list)
    removed_segments: list[str] = Field(default_factory=list)


class CopyComparisonResult(BaseModel):
    """Factual comparison of copy, CTA, and metadata between two ``AdVariant``s."""

    baseline_ad_id: str
    candidate_ad_id: str
    baseline: CopyInspectionResult
    candidate: CopyInspectionResult
    changed_elements: list[str] = Field(default_factory=list)
    unchanged_elements: list[str] = Field(default_factory=list)
    diffs: list[TextDiffSummary] = Field(default_factory=list)
    summary: str


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = " ".join(item.split()).strip()
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
    return result


def extract_opening_line(ad_copy: str | None) -> str | None:
    """Return the first non-empty line of *ad_copy*, or ``None`` if absent."""
    if not ad_copy or not ad_copy.strip():
        return None
    for line in ad_copy.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def extract_opening_hook(ad_copy: str | None) -> str | None:
    """Return the opening sentence or clause from the first non-empty line."""
    first_line = extract_opening_line(ad_copy)
    if first_line is None:
        return None
    parts = _SENTENCE_SPLIT_RE.split(first_line, maxsplit=1)
    return parts[0].strip() if parts else first_line


def split_sentences(ad_copy: str | None) -> list[str]:
    """Split *ad_copy* into non-empty trimmed sentences/lines."""
    if not ad_copy or not ad_copy.strip():
        return []
    sentences: list[str] = []
    for line in ad_copy.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        for part in _SENTENCE_SPLIT_RE.split(stripped_line):
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def extract_price_mentions(text: str | None) -> list[str]:
    """Extract currency/price mentions from *text*."""
    if not text or not text.strip():
        return []
    return _dedupe_preserve_order(_PRICE_RE.findall(text))


def extract_offer_mentions(text: str | None) -> list[str]:
    """Extract promotional/discount/free-offer phrases from *text*."""
    if not text or not text.strip():
        return []
    matches: list[str] = []
    for pattern in _OFFER_PATTERNS:
        matches.extend(pattern.findall(text))
    return _dedupe_preserve_order(matches)


def inspect_ad_copy(ad: AdVariant) -> CopyInspectionResult:
    """Inspect an ``AdVariant``'s copy, CTA, brand, and source."""
    raw_copy = ad.ad_copy if ad.ad_copy and ad.ad_copy.strip() else None
    raw_cta = ad.cta.strip() if ad.cta and ad.cta.strip() else None

    combined_text = "\n".join(part for part in (raw_copy, raw_cta) if part)
    non_empty_lines = (
        [ln.strip() for ln in raw_copy.splitlines() if ln.strip()]
        if raw_copy is not None
        else []
    )

    return CopyInspectionResult(
        ad_id=ad.ad_id,
        campaign_id=ad.campaign_id,
        ad_source=ad.ad_source,
        brand=ad.brand,
        has_copy=raw_copy is not None,
        ad_copy=raw_copy,
        opening_line=extract_opening_line(raw_copy),
        opening_hook=extract_opening_hook(raw_copy),
        sentences=split_sentences(raw_copy),
        cta=raw_cta,
        has_cta=raw_cta is not None,
        offer_mentions=extract_offer_mentions(combined_text),
        price_mentions=extract_price_mentions(combined_text),
        word_count=len(raw_copy.split()) if raw_copy is not None else 0,
        char_count=len(raw_copy) if raw_copy is not None else 0,
        line_count=len(non_empty_lines),
    )


def _compute_word_segments(
    baseline_text: str | None,
    candidate_text: str | None,
) -> tuple[list[str], list[str]]:
    """Return ``(added_segments, removed_segments)`` via word-level SequenceMatcher."""
    a_tokens = (baseline_text or "").split()
    b_tokens = (candidate_text or "").split()
    matcher = difflib.SequenceMatcher(a=a_tokens, b=b_tokens, autojunk=False)
    added: list[str] = []
    removed: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete") and i2 > i1:
            removed.append(" ".join(a_tokens[i1:i2]))
        if tag in ("replace", "insert") and j2 > j1:
            added.append(" ".join(b_tokens[j1:j2]))
    return added, removed


def _build_field_diff(
    field: str,
    baseline_val: str | None,
    candidate_val: str | None,
    *,
    baseline_label: str,
    candidate_label: str,
    include_unified: bool = False,
) -> TextDiffSummary:
    changed = (baseline_val or "") != (candidate_val or "")
    unified: list[str] = []
    added: list[str] = []
    removed: list[str] = []

    if changed:
        added, removed = _compute_word_segments(baseline_val, candidate_val)
        if include_unified:
            a_lines = (baseline_val or "").splitlines()
            b_lines = (candidate_val or "").splitlines()
            unified = list(
                difflib.unified_diff(
                    a_lines,
                    b_lines,
                    fromfile=baseline_label,
                    tofile=candidate_label,
                    lineterm="",
                )
            )

    return TextDiffSummary(
        field=field,
        baseline_value=baseline_val,
        candidate_value=candidate_val,
        changed=changed,
        unified_diff=unified,
        added_segments=added,
        removed_segments=removed,
    )


def compare_ad_copy(
    baseline: AdVariant,
    candidate: AdVariant,
) -> CopyComparisonResult:
    """Compare two ``AdVariant``s and return concrete factual text diffs.

    Does not infer performance effects; only reports observed differences
    across ``ad_copy``, ``opening_line``, ``opening_hook``, ``cta``,
    ``offer_mentions``, ``price_mentions``, ``brand``, and ``ad_source``.
    """
    base_res = inspect_ad_copy(baseline)
    cand_res = inspect_ad_copy(candidate)

    diffs: list[TextDiffSummary] = [
        _build_field_diff(
            "ad_copy",
            base_res.ad_copy,
            cand_res.ad_copy,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
            include_unified=True,
        ),
        _build_field_diff(
            "opening_line",
            base_res.opening_line,
            cand_res.opening_line,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "opening_hook",
            base_res.opening_hook,
            cand_res.opening_hook,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "cta",
            base_res.cta,
            cand_res.cta,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "offer_mentions",
            ", ".join(base_res.offer_mentions) or None,
            ", ".join(cand_res.offer_mentions) or None,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "price_mentions",
            ", ".join(base_res.price_mentions) or None,
            ", ".join(cand_res.price_mentions) or None,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "brand",
            base_res.brand,
            cand_res.brand,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
        _build_field_diff(
            "ad_source",
            base_res.ad_source,
            cand_res.ad_source,
            baseline_label=baseline.ad_id,
            candidate_label=candidate.ad_id,
        ),
    ]

    changed_elements = [d.field for d in diffs if d.changed]
    unchanged_elements = [d.field for d in diffs if not d.changed]

    if not changed_elements:
        summary = (
            f"No copy, CTA, brand, or source differences between "
            f"{baseline.ad_id} and {candidate.ad_id}."
        )
    else:
        summary = (
            f"Differences between {baseline.ad_id} and {candidate.ad_id} in: "
            f"{', '.join(changed_elements)}."
        )

    return CopyComparisonResult(
        baseline_ad_id=baseline.ad_id,
        candidate_ad_id=candidate.ad_id,
        baseline=base_res,
        candidate=cand_res,
        changed_elements=changed_elements,
        unchanged_elements=unchanged_elements,
        diffs=diffs,
        summary=summary,
    )
