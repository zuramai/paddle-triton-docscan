from __future__ import annotations

import os
from dataclasses import dataclass


def _get_bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).strip().lower() in {"1", "true", "yes", "on"}


_TIER_MODELS = {
    "tiny":   ("PP-OCRv6_tiny_det",   "PP-OCRv6_tiny_rec"),
    "small":  ("PP-OCRv6_small_det",  "PP-OCRv6_small_rec"),
    "medium": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
}


@dataclass(frozen=True)
class Settings:
    # Inference backend selection.
    backend: str                       # local | triton  (local = in-process PaddleOCR; triton = remote Triton)
    engine: str                       # onnxruntime | paddle_static | paddle_dynamic (local backend only)
    device: str                       # cpu | gpu:0 | mps
    model_tier: str                   # tiny | small | medium
    text_det_model: str
    text_rec_model: str
    lang: str
    # Triton client settings (used when backend == "triton").
    triton_url: str                   # e.g. localhost:8000 (HTTP) or localhost:8001 (gRPC)
    triton_model: str                 # Triton model name
    triton_protocol: str              # http | grpc
    # Sub-pipeline toggles. Defaults are speed-oriented; re-enable via env for accuracy.
    use_formula_recognition: bool
    use_doc_orientation_classify: bool
    use_doc_unwarping: bool
    use_textline_orientation: bool
    use_table_recognition: bool
    use_chart_recognition: bool
    use_seal_recognition: bool
    use_region_detection: bool
    # Resolution / size controls.
    pdf_render_scale: float           # maps to PADDLE_PDX_PDF_RENDER_SCALE (1.0=72dpi,2.0=144dpi)
    max_image_dim: int                # downscale large images so the longest side <= this (0=no cap)
    text_det_limit_side_len: int      # OCR text-detection input side cap (0=engine default)
    host: str
    port: int
    max_file_mb: int
    max_pages: int

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024


def load_settings() -> Settings:
    tier = os.getenv("MODEL_TIER", "tiny").strip().lower()
    if tier not in _TIER_MODELS:
        raise ValueError(f"MODEL_TIER must be one of {list(_TIER_MODELS)}, got {tier!r}")
    det, rec = _TIER_MODELS[tier]

    backend = os.getenv("BACKEND", "local").strip().lower()
    if backend not in {"local", "triton"}:
        raise ValueError(f"BACKEND must be 'local' or 'triton', got {backend!r}")

    engine = os.getenv("ENGINE", "onnxruntime").strip().lower()
    if engine == "onnxruntime":
        # Formula recognition is unavailable on the ONNX path.
        use_formula = False
    else:
        use_formula = _get_bool("USE_FORMULA_RECOGNITION", False)

    pdf_scale = float(os.getenv("PDF_RENDER_SCALE", "1.5"))
    # PaddleX reads this at import time; set it before paddleocr is imported.
    os.environ.setdefault("PADDLE_PDX_PDF_RENDER_SCALE", str(pdf_scale))

    det_side = int(os.getenv("TEXT_DET_LIMIT_SIDE_LEN", "0") or 0)

    protocol = os.getenv("TRITON_PROTOCOL", "http").strip().lower()
    if protocol not in {"http", "grpc"}:
        raise ValueError(f"TRITON_PROTOCOL must be 'http' or 'grpc', got {protocol!r}")

    s = Settings(
        backend=backend,
        engine=engine,
        device=os.getenv("DEVICE", "cpu").strip(),
        model_tier=tier,
        text_det_model=os.getenv("TEXT_DET_MODEL", det),
        text_rec_model=os.getenv("TEXT_REC_MODEL", rec),
        lang=os.getenv("OCR_LANG", "en").strip(),
        triton_url=os.getenv("TRITON_URL", "localhost:8000").strip(),
        triton_model=os.getenv("TRITON_MODEL", "pp_structurev3").strip(),
        triton_protocol=protocol,
        use_formula_recognition=use_formula,
        use_doc_orientation_classify=_get_bool("USE_DOC_ORIENTATION_CLASSIFY", False),
        use_doc_unwarping=_get_bool("USE_DOC_UNWARPING", False),
        use_textline_orientation=_get_bool("USE_TEXTLINE_ORIENTATION", False),
        use_table_recognition=_get_bool("USE_TABLE_RECOGNITION", True),
        use_chart_recognition=_get_bool("USE_CHART_RECOGNITION", False),
        use_seal_recognition=_get_bool("USE_SEAL_RECOGNITION", False),
        use_region_detection=_get_bool("USE_REGION_DETECTION", False),
        pdf_render_scale=pdf_scale,
        max_image_dim=int(os.getenv("MAX_IMAGE_DIM", "2000")),
        text_det_limit_side_len=det_side,
        host=os.getenv("HOST", "0.0.0.0").strip(),
        port=int(os.getenv("PORT", "8000")),
        max_file_mb=int(os.getenv("MAX_FILE_MB", "25")),
        max_pages=int(os.getenv("MAX_PAGES", "50")),
    )
    return s


settings = load_settings()
