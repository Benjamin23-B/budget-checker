"""Tests for code/creative/copy_inspector.py and code/creative/image_inspector.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from code.creative import (
    compare_ad_copy,
    compute_sha256,
    extract_offer_mentions,
    extract_opening_hook,
    extract_opening_line,
    extract_price_mentions,
    inspect_ad_copy,
    inspect_ad_images,
    inspect_image_asset,
)
from code.repositories import get_ad_by_id
from code.schemas import AdVariant


def _make_ad(**overrides) -> AdVariant:
    defaults = {
        "ad_id": "ad_test_1",
        "campaign_id": "campaign_test",
        "ad_copy": "Order ahead in the app. Save $5 on your first order!",
        "cta": "Order Now",
        "media_path": None,
        "ad_source": "campaign",
        "brand": "TestBrand",
    }
    defaults.update(overrides)
    return AdVariant(**defaults)


def test_copy_extraction_helpers() -> None:
    copy = "Planning dinners for the week?\nBuild your first basket for $19.99 and get free delivery."
    assert extract_opening_line(copy) == "Planning dinners for the week?"
    assert extract_opening_hook(copy) == "Planning dinners for the week?"
    assert extract_price_mentions(copy) == ["$19.99"]
    assert extract_offer_mentions(copy) == ["free delivery"]

    assert extract_opening_line(None) is None
    assert extract_opening_line("   \n  ") is None
    assert extract_price_mentions("Only USD 25 or $1,200") == ["USD 25", "$1,200"]
    assert extract_offer_mentions("Take up to 40% off with promo code SAVE10") == [
        "up to 40% off",
        "promo code SAVE10",
    ]


def test_inspect_ad_copy_real_dataset_ads() -> None:
    ad_09 = get_ad_by_id("ad_09")
    assert ad_09 is not None
    res_09 = inspect_ad_copy(ad_09)
    assert res_09.has_copy is True
    assert res_09.has_cta is True
    assert res_09.cta == "Shop Now"
    assert res_09.brand == "Target"
    assert res_09.opening_hook == "Apple Watch Series 12."
    assert "save 5%" in [m.lower() for m in res_09.offer_mentions]

    ad_59 = get_ad_by_id("ad_59")
    assert ad_59 is not None
    res_59 = inspect_ad_copy(ad_59)
    assert res_59.line_count == 3
    assert res_59.opening_line == "Schedule a test post"

    ad_116 = get_ad_by_id("ad_116")
    assert ad_116 is not None
    res_116 = inspect_ad_copy(ad_116)
    assert res_116.has_copy is False
    assert res_116.has_cta is False
    assert res_116.word_count == 0


def test_compare_ad_copy_diffs_and_no_speculation() -> None:
    base = _make_ad(
        ad_id="ad_a",
        ad_copy="Need coffee fast? Order ahead in the app.",
        cta="Install Now",
    )
    cand = _make_ad(
        ad_id="ad_b",
        ad_copy="Skip the morning line. Order ahead in the app and save 10% off.",
        cta="Order Now",
    )

    cmp_res = compare_ad_copy(base, cand)
    assert "ad_copy" in cmp_res.changed_elements
    assert "opening_line" in cmp_res.changed_elements
    assert "opening_hook" in cmp_res.changed_elements
    assert "cta" in cmp_res.changed_elements
    assert "offer_mentions" in cmp_res.changed_elements
    assert "brand" in cmp_res.unchanged_elements
    assert "ad_source" in cmp_res.unchanged_elements

    copy_diff = next(d for d in cmp_res.diffs if d.field == "ad_copy")
    assert copy_diff.changed is True
    assert copy_diff.unified_diff
    assert copy_diff.added_segments
    assert copy_diff.removed_segments

    same_res = compare_ad_copy(base, base)
    assert same_res.changed_elements == []
    assert "No copy, CTA, brand, or source differences" in same_res.summary


def test_image_inspector_real_single_and_carousel_ads() -> None:
    ad_28 = get_ad_by_id("ad_28")
    assert ad_28 is not None
    results = inspect_ad_images(ad_28, visual_inspect=False)
    assert len(results) == 1
    prov = results[0]
    assert prov.ad_id == "ad_28"
    assert prov.exists is True
    assert prov.status == "ok"
    assert prov.sha256 is not None and len(prov.sha256) == 64
    assert prov.width is not None and prov.width > 0
    assert prov.height is not None and prov.height > 0
    assert prov.format == "JPEG"
    assert prov.visual_inspect_status == "not_requested"
    assert prov.visual_summary is None

    ad_36 = get_ad_by_id("ad_36")
    assert ad_36 is not None
    carousel = inspect_ad_images(ad_36, visual_inspect=False)
    assert len(carousel) == 8
    assert all(item.status == "ok" and item.exists for item in carousel)


def test_image_inspector_missing_and_invalid_paths(tmp_path: Path) -> None:
    empty_res = inspect_image_asset("ad_empty", "")
    assert empty_res.exists is False
    assert empty_res.status == "missing_media_path"

    none_res = inspect_image_asset("ad_none", None)
    assert none_res.exists is False
    assert none_res.status == "missing_media_path"

    missing_res = inspect_image_asset(
        "ad_missing", "media/does-not-exist.jpg", dataset_dir=tmp_path
    )
    assert missing_res.exists is False
    assert missing_res.status == "file_not_found"

    bad_file = tmp_path / "media" / "not_an_image.mp4"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"not-a-valid-image-stream")
    invalid_res = inspect_image_asset(
        "ad_video", "media/not_an_image.mp4", dataset_dir=tmp_path
    )
    assert invalid_res.exists is True
    assert invalid_res.status == "unsupported_or_invalid_image"
    assert invalid_res.sha256 == compute_sha256(bad_file)


def test_image_inspector_conditional_vision_and_disk_cache(tmp_path: Path) -> None:
    img_rel = "media/sample.png"
    img_path = tmp_path / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 80), color=(20, 100, 200)).save(img_path, format="PNG")

    cache_dir = tmp_path / "vision_cache"

    # Skips cleanly when API key is empty
    skipped = inspect_image_asset(
        "ad_img",
        img_rel,
        dataset_dir=tmp_path,
        visual_inspect=True,
        api_key="",
        cache_dir=cache_dir,
    )
    assert skipped.status == "ok"
    assert skipped.visual_inspect_status == "skipped_no_api_key"
    assert skipped.visual_summary is None

    # Calls Gemini when API key is provided, then hits disk cache on repeat
    with patch(
        "code.creative.image_inspector._run_gemini_vision",
        return_value="Blue rectangular banner with no text.",
    ) as mock_vision:
        first = inspect_image_asset(
            "ad_img",
            img_rel,
            dataset_dir=tmp_path,
            visual_inspect=True,
            api_key="fake-key",
            model="gemini-2.5-flash",
            cache_dir=cache_dir,
            prompt_version="v1",
        )
        assert first.visual_inspect_status == "ok"
        assert first.visual_summary == "Blue rectangular banner with no text."
        assert mock_vision.call_count == 1

        second = inspect_image_asset(
            "ad_img",
            img_rel,
            dataset_dir=tmp_path,
            visual_inspect=True,
            api_key="fake-key",
            model="gemini-2.5-flash",
            cache_dir=cache_dir,
            prompt_version="v1",
        )
        assert second.visual_inspect_status == "cached"
        assert second.visual_summary == "Blue rectangular banner with no text."
        assert mock_vision.call_count == 1

        # Different prompt_version misses cache
        third = inspect_image_asset(
            "ad_img",
            img_rel,
            dataset_dir=tmp_path,
            visual_inspect=True,
            api_key="fake-key",
            model="gemini-2.5-flash",
            cache_dir=cache_dir,
            prompt_version="v2",
        )
        assert third.visual_inspect_status == "ok"
        assert mock_vision.call_count == 2
