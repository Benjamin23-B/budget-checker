"""Image asset provenance and conditional Gemini vision inspection.

Verifies image files at ``DATASET_DIR / media_path``, computes SHA-256 content
hashes, inspects dimensions/format/mode via Pillow, and optionally runs
Gemini 2.5 Flash vision inspection with disk caching keyed by
``(sha256, prompt_version, model)``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Optional

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from code.config import DATASET_DIR, GEMINI_API_KEY, GEMINI_MODEL, REPO_ROOT
from code.schemas import AdVariant

PROMPT_VERSION = "v1"
DEFAULT_VISION_CACHE_DIR: Path = REPO_ROOT / ".cache" / "vision"
DEFAULT_VISION_PROMPT = (
    "Describe this advertisement image factually and concisely: main subject, "
    "product or offer shown, any visible on-image text or CTA, brand elements, "
    "and overall layout. Do not speculate about ad performance."
)

_FORMAT_MIME_MAP: dict[str, str] = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}


class ImageAssetProvenance(BaseModel):
    """Provenance and inspection result for a single image asset."""

    ad_id: str
    media_path: Optional[str] = None
    resolved_path: Optional[str] = None
    exists: bool = False
    status: Literal[
        "ok",
        "missing_media_path",
        "file_not_found",
        "unsupported_or_invalid_image",
    ]
    sha256: Optional[str] = None
    file_size_bytes: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    mode: Optional[str] = None
    visual_summary: Optional[str] = None
    visual_inspect_status: Literal[
        "not_requested",
        "skipped_no_api_key",
        "cached",
        "ok",
        "error",
    ] = "not_requested"
    visual_inspect_model: Optional[str] = None
    prompt_version: Optional[str] = None
    error: Optional[str] = None


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of *file_path*."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _sanitize_cache_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)


def _vision_cache_path(
    cache_dir: Path,
    sha256: str,
    prompt_version: str,
    model: str,
) -> Path:
    safe_ver = _sanitize_cache_token(prompt_version)
    safe_model = _sanitize_cache_token(model)
    return cache_dir / f"{sha256}_{safe_ver}_{safe_model}.json"


def _read_vision_cache(
    cache_path: Path,
    *,
    sha256: str,
    prompt_version: str,
    model: str,
) -> str | None:
    if not cache_path.is_file():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        payload.get("sha256") == sha256
        and payload.get("prompt_version") == prompt_version
        and payload.get("model") == model
        and isinstance(payload.get("visual_summary"), str)
    ):
        return payload["visual_summary"]
    return None


def _write_vision_cache(
    cache_path: Path,
    *,
    sha256: str,
    prompt_version: str,
    model: str,
    visual_summary: str,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sha256": sha256,
        "prompt_version": prompt_version,
        "model": model,
        "visual_summary": visual_summary,
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_gemini_vision(
    image_path: Path,
    *,
    image_format: str | None,
    api_key: str,
    model: str,
    prompt: str,
) -> str:
    from google import genai
    from google.genai import types

    mime_type = _FORMAT_MIME_MAP.get((image_format or "").upper(), "image/jpeg")
    image_bytes = image_path.read_bytes()
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise RuntimeError("Gemini vision response returned empty text.")
    return str(text).strip()


def inspect_image_asset(
    ad_id: str,
    media_path: str | None,
    *,
    dataset_dir: Path = DATASET_DIR,
    visual_inspect: bool = False,
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    cache_dir: Path | None = None,
    prompt_version: str = PROMPT_VERSION,
    prompt: str = DEFAULT_VISION_PROMPT,
) -> ImageAssetProvenance:
    """Inspect a single image asset at ``dataset_dir / media_path``.

    Handles missing/empty *media_path* and missing/invalid files gracefully.
    Runs Gemini vision inspection only when ``visual_inspect=True`` and an API
    key is available, caching results on disk by ``(sha256, prompt_version, model)``.
    """
    cleaned_path = media_path.strip() if media_path else ""
    if not cleaned_path:
        return ImageAssetProvenance(
            ad_id=ad_id,
            media_path=media_path,
            exists=False,
            status="missing_media_path",
            error="media_path is empty or None.",
        )

    full_path = dataset_dir / cleaned_path
    if not full_path.is_file():
        return ImageAssetProvenance(
            ad_id=ad_id,
            media_path=cleaned_path,
            resolved_path=str(full_path),
            exists=False,
            status="file_not_found",
            error=f"Image file not found: {full_path}",
        )

    sha256 = compute_sha256(full_path)
    file_size_bytes = full_path.stat().st_size

    try:
        with Image.open(full_path) as img:
            width, height = img.size
            img_format = img.format
            img_mode = img.mode
    except (UnidentifiedImageError, OSError) as exc:
        return ImageAssetProvenance(
            ad_id=ad_id,
            media_path=cleaned_path,
            resolved_path=str(full_path),
            exists=True,
            status="unsupported_or_invalid_image",
            sha256=sha256,
            file_size_bytes=file_size_bytes,
            error=str(exc),
        )

    provenance = ImageAssetProvenance(
        ad_id=ad_id,
        media_path=cleaned_path,
        resolved_path=str(full_path),
        exists=True,
        status="ok",
        sha256=sha256,
        file_size_bytes=file_size_bytes,
        width=width,
        height=height,
        format=img_format,
        mode=img_mode,
    )

    if not visual_inspect:
        return provenance

    effective_api_key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
    if not effective_api_key:
        provenance.visual_inspect_status = "skipped_no_api_key"
        return provenance

    effective_cache_dir = cache_dir or DEFAULT_VISION_CACHE_DIR
    cache_path = _vision_cache_path(
        effective_cache_dir, sha256, prompt_version, model
    )
    cached_summary = _read_vision_cache(
        cache_path, sha256=sha256, prompt_version=prompt_version, model=model
    )
    if cached_summary is not None:
        provenance.visual_summary = cached_summary
        provenance.visual_inspect_status = "cached"
        provenance.visual_inspect_model = model
        provenance.prompt_version = prompt_version
        return provenance

    try:
        summary = _run_gemini_vision(
            full_path,
            image_format=img_format,
            api_key=effective_api_key,
            model=model,
            prompt=prompt,
        )
        _write_vision_cache(
            cache_path,
            sha256=sha256,
            prompt_version=prompt_version,
            model=model,
            visual_summary=summary,
        )
        provenance.visual_summary = summary
        provenance.visual_inspect_status = "ok"
        provenance.visual_inspect_model = model
        provenance.prompt_version = prompt_version
    except Exception as exc:
        provenance.visual_inspect_status = "error"
        provenance.visual_inspect_model = model
        provenance.prompt_version = prompt_version
        provenance.error = f"Vision inspection failed: {exc}"

    return provenance


def inspect_ad_images(
    ad: AdVariant,
    *,
    dataset_dir: Path = DATASET_DIR,
    visual_inspect: bool = False,
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    cache_dir: Path | None = None,
    prompt_version: str = PROMPT_VERSION,
    prompt: str = DEFAULT_VISION_PROMPT,
) -> list[ImageAssetProvenance]:
    """Inspect all image paths associated with *ad* (handles newline-separated carousels)."""
    if not ad.media_path or not ad.media_path.strip():
        return [
            inspect_image_asset(
                ad.ad_id,
                ad.media_path,
                dataset_dir=dataset_dir,
                visual_inspect=visual_inspect,
                api_key=api_key,
                model=model,
                cache_dir=cache_dir,
                prompt_version=prompt_version,
                prompt=prompt,
            )
        ]

    paths = [p.strip() for p in ad.media_path.splitlines() if p.strip()]
    return [
        inspect_image_asset(
            ad.ad_id,
            path,
            dataset_dir=dataset_dir,
            visual_inspect=visual_inspect,
            api_key=api_key,
            model=model,
            cache_dir=cache_dir,
            prompt_version=prompt_version,
            prompt=prompt,
        )
        for path in paths
    ]
