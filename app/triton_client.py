"""Triton HTTP/gRPC client. Sends raw file bytes to the `pp_structurev3` Triton
model and returns the same dict shape as the local converter:
    {"markdown": str, "pages": [...], "meta": {...}}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .config import settings

log = logging.getLogger("ppocr-docscan.triton")

_client: Any = None


def _get_client() -> Any:
    global _client
    if _client is None:
        if settings.triton_protocol == "grpc":
            import tritonclient.grpc as tritonclient
        else:
            import tritonclient.http as tritonclient
        _client = tritonclient.InferenceServerClient(url=settings.triton_url)
        log.info("Connected to Triton %s (%s) model=%s",
                 settings.triton_url, settings.triton_protocol, settings.triton_model)
    return _client


def is_server_live() -> bool:
    try:
        return bool(_get_client().is_server_live())
    except Exception:
        return False


def convert_via_triton(path: str | Path) -> dict:
    data = Path(path).read_bytes()
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        arr = np.zeros(0, dtype=np.uint8)

    if settings.triton_protocol == "grpc":
        import tritonclient.grpc as tc
        inp = tc.InferInput("file", arr.shape, "UINT8")
        inp.set_data_from_numpy(arr)
        outputs = [tc.InferRequestedOutput("markdown"), tc.InferRequestedOutput("result")]
    else:
        import tritonclient.http as tc
        inp = tc.InferInput("file", arr.shape, "UINT8")
        inp.set_data_from_numpy(arr)
        outputs = [tc.InferRequestedOutput("markdown"), tc.InferRequestedOutput("result")]

    client = _get_client()
    resp = client.infer(
        model_name=settings.triton_model,
        inputs=[inp],
        outputs=outputs,
    )

    result_bytes = resp.as_numpy("result")
    if result_bytes is None:
        # Fall back to the markdown-only output.
        md_bytes = resp.as_numpy("markdown").tobytes()
        return {"markdown": md_bytes.decode("utf-8", "replace"), "pages": [], "meta": {}}

    payload = result_bytes.tobytes().decode("utf-8", "replace")
    result = json.loads(payload)
    # Ensure required keys exist.
    result.setdefault("markdown", "")
    result.setdefault("pages", [])
    result.setdefault("meta", {})
    result.setdefault("meta", {})  # noqa
    if "device" not in result.get("meta", {}):
        result["meta"]["backend"] = "triton"
        result["meta"]["model"] = settings.triton_model
    return result
