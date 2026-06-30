from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse

from .config import settings
from .converter import convert
from .engine import get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("ppocr-docscan")

app = FastAPI(
    title="ppocr-docscan",
    version="0.1.0",
    description="Document (PDF/image) to Markdown via PaddleOCR PP-StructureV3.",
)

_ALLOWED_CONTENT = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/tiff",
    "image/bmp",
    "image/gif",
}

_CT_SUFFIX = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/tiff": ".tif",
    "image/bmp": ".bmp",
    "image/gif": ".gif",
}


@app.get("/")
def root():
    return {
        "service": "ppocr-docscan",
        "backend": settings.backend,
        "engine": settings.engine,
        "device": settings.device,
        "model_tier": settings.model_tier,
        "triton": f"{settings.triton_protocol}://{settings.triton_url}/{settings.triton_model}"
                  if settings.backend == "triton" else None,
        "endpoints": ["/v1/ocr", "/healthz"],
    }


@app.get("/healthz")
def healthz():
    if settings.backend == "triton":
        from .triton_client import is_server_live
        return {"status": "ok" if is_server_live() else "triton-unreachable"}
    return {"status": "ok", "backend": settings.backend}


@app.post("/v1/ocr")
async def ocr(
    file: UploadFile = File(...),
    format: str = Query("json", pattern="^(json|raw)$"),
):
    ct = (file.content_type or "").lower()
    if ct and ct not in _ALLOWED_CONTENT:
        raise HTTPException(415, f"Unsupported content type: {file.content_type}")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > settings.max_file_bytes:
        raise HTTPException(413, f"File too large (>{settings.max_file_mb}MB)")

    suffix = Path(file.filename or "").suffix or _CT_SUFFIX.get(ct, ".bin")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        result = convert(tmp.name)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Conversion failed")
        raise HTTPException(500, f"Conversion failed: {e}") from e
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    if format == "raw":
        return PlainTextResponse(result["markdown"])
    return result


def main() -> None:
    import uvicorn

    log.info("Starting ppocr-docscan | backend=%s host=%s port=%s",
             settings.backend, settings.host, settings.port)
    if settings.backend == "local":
        get_engine()  # eager warm-up
    else:
        from .triton_client import is_server_live
        log.info("Triton server live: %s", is_server_live())
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
