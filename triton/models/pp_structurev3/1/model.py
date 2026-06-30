"""Triton Python backend wrapping PaddleOCR PP-StructureV3.

Input (uint8, dims [-1]): raw bytes of a PDF or image.
Output:
  - markdown (uint8, dims [-1]): utf-8 bytes of the merged Markdown.
  - result   (uint8, dims [-1]): utf-8 bytes of JSON {markdown, pages, meta}.

Configuration is via environment variables (set on the Triton container):
  DEVICE (gpu:0), MODEL_TIER (tiny|small|medium), OCR_LANG (en),
  USE_TABLE_RECOGNITION (true), USE_DOC_ORIENTATION_CLASSIFY (false),
  USE_DOC_UNWARPING (false), USE_TEXTLINE_ORIENTATION (false),
  USE_CHART_RECOGNITION (false), USE_SEAL_RECOGNITION (false),
  USE_REGION_DETECTION (false), MAX_PAGES (50).
"""
import json
import os
import threading
from typing import List

import numpy as np

# triton_python_backend_utils is injected by the Triton Python backend runtime.
import triton_python_backend_utils as pb_utils  # type: ignore


_TIER_MODELS = {
    "tiny":   ("PP-OCRv6_tiny_det",   "PP-OCRv6_tiny_rec"),
    "small":  ("PP-OCRv6_small_det",  "PP-OCRv6_small_rec"),
    "medium": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
}


def _envbool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _sniff_ext(b: bytes) -> str:
    if b[:4] == b"%PDF":
        return ".pdf"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    if b[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if b[:2] == b"BM":
        return ".bmp"
    return ".bin"


def _page_markdown(res) -> str:
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        return str(md.get("markdown_texts", ""))
    return str(md) if md else ""


class TritonPythonModel:
    """PP-StructureV3 pipeline exposed as a single Triton model."""

    def initialize(self, args):
        self._lock = threading.Lock()
        from paddleocr import PPStructureV3

        tier = os.getenv("MODEL_TIER", "tiny").strip().lower()
        det, rec = _TIER_MODELS.get(tier, _TIER_MODELS["tiny"])
        device = os.getenv("DEVICE", "gpu:0")

        self._max_pages = int(os.getenv("MAX_PAGES", "50"))
        kwargs = dict(
            engine="onnxruntime",
            device=device,
            lang=os.getenv("OCR_LANG", "en"),
            text_detection_model_name=det,
            text_recognition_model_name=rec,
            use_formula_recognition=False,  # unsupported on onnxruntime engine
            use_doc_orientation_classify=_envbool("USE_DOC_ORIENTATION_CLASSIFY", False),
            use_doc_unwarping=_envbool("USE_DOC_UNWARPING", False),
            use_textline_orientation=_envbool("USE_TEXTLINE_ORIENTATION", False),
            use_table_recognition=_envbool("USE_TABLE_RECOGNITION", True),
            use_chart_recognition=_envbool("USE_CHART_RECOGNITION", False),
            use_seal_recognition=_envbool("USE_SEAL_RECOGNITION", False),
            use_region_detection=_envbool("USE_REGION_DETECTION", False),
        )
        print(f"[pp_structurev3] loading PP-StructureV3 device={device} tier={tier}", flush=True)
        self.engine = PPStructureV3(**kwargs)
        print("[pp_structurev3] ready", flush=True)

    def _run(self, file_bytes: bytes) -> dict:
        import tempfile

        suffix = _sniff_ext(file_bytes)
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            with self._lock:
                results = self.engine.predict(input=tmp.name)

        pages: List[dict] = []
        md_dicts = []
        for i, res in enumerate(results, start=1):
            pages.append({"page": i, "markdown": _page_markdown(res)})
            md_attr = getattr(res, "markdown", None)
            if isinstance(md_attr, dict):
                md_dicts.append(md_attr)
            if i >= self._max_pages:
                break

        concat = getattr(self.engine, "concatenate_markdown_pages", None)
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
            "meta": {"engine": "onnxruntime", "device": "gpu", "n_pages": len(pages)},
        }

    def execute(self, requests):
        responses = []
        for req in requests:
            file_tensor = pb_utils.get_input_tensor_by_name(req, "file")
            if file_tensor is None:
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError("Missing input tensor 'file'")))
                continue
            arr = file_tensor.as_numpy()
            file_bytes = arr.tobytes() if arr is not None else b""

            try:
                result = self._run(file_bytes)
                markdown = result["markdown"]
                md_arr = np.frombuffer(markdown.encode("utf-8"), dtype=np.uint8)
                res_arr = np.frombuffer(json.dumps(result).encode("utf-8"), dtype=np.uint8)
                responses.append(pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor("markdown", md_arr),
                    pb_utils.Tensor("result", res_arr),
                ]))
            except Exception as e:  # noqa
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"OCR failed: {e}")))
        return responses

    def finalize(self):
        try:
            self.engine = None
        except Exception:
            pass
