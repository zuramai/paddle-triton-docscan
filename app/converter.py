from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from .config import settings
from .engine import get_engine

log = logging.getLogger("ppocr-docscan.converter")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"}


def _maybe_downscale(path: Path) -> Path:
    """Downscale large images so the longest side <= MAX_IMAGE_DIM. Returns a
    (possibly temporary) path. Temporary files are cleaned up by the caller."""
    if settings.max_image_dim <= 0 or path.suffix.lower() not in _IMAGE_EXTS:
        return path
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        longest = max(w, h)
        if longest <= settings.max_image_dim:
            return path
        scale = settings.max_image_dim / longest
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=path.suffix)
        tmp.close()
        with Image.open(path) as im:
            im.convert("RGB").resize(new_size, Image.LANCZOS).save(tmp.name)
        log.info("Downscaled %s %dx%d -> %dx%d", path.name, w, h, *new_size)
        return Path(tmp.name)
    except Exception:
        log.exception("Downscale failed; using original image")
        return path


def _page_markdown(res: Any) -> str:
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        return str(md.get("markdown_texts", ""))
    if md is None:
        return ""
    return str(md)


def convert(path: str | Path) -> dict:
    if settings.backend == "triton":
        from .triton_client import convert_via_triton
        return convert_via_triton(path)
    return _convert_local(path)


def _convert_local(path: str | Path) -> dict:
    engine = get_engine()
    src = Path(path)
    prepared = _maybe_downscale(src)
    tmp_clean = prepared if prepared != src else None
    try:
        results = engine.predict(input=str(prepared))
    finally:
        if tmp_clean is not None:
            try:
                os.unlink(tmp_clean)
            except OSError:
                pass

    pages: list[dict] = []
    md_dicts: list[dict] = []
    for i, res in enumerate(results, start=1):
        text = _page_markdown(res)
        pages.append({"page": i, "markdown": text})
        md_attr = getattr(res, "markdown", None)
        if isinstance(md_attr, dict):
            md_dicts.append(md_attr)
        if i >= settings.max_pages:
            log.warning("Reached MAX_PAGES=%d, truncating", settings.max_pages)
            break

    concat = getattr(engine, "concatenate_markdown_pages", None)
    if callable(concat) and md_dicts:
        try:
            merged = concat(md_dicts)
            markdown = merged if isinstance(merged, str) else "\n\n---\n\n".join(
                m.get("markdown_texts", "") for m in md_dicts
            )
        except Exception:
            markdown = "\n\n---\n\n".join(m.get("markdown_texts", "") for m in md_dicts)
    else:
        markdown = "\n\n---\n\n".join(p["markdown"] for p in pages)

    return {
        "markdown": markdown,
        "pages": pages,
        "meta": {
            "engine": settings.engine,
            "device": settings.device,
            "model_tier": settings.model_tier,
            "n_pages": len(pages),
        },
    }
