# ppocr-docscan

Document (PDF / image) → **Markdown** HTTP service, powered by **PaddleOCR PP-StructureV3** with **ONNX Runtime** (CPU by default, GPU via env). Reads document layout and tables and returns LLM-ready Markdown.

## Why PP-StructureV3 (not plain PP-OCRv6)?

Plain `PaddleOCR` (PP-OCRv6) is **text-only**. `PPStructureV3` adds layout detection + table recognition (`table_recognition_v2`) + formula recognition and **produces Markdown natively** — exactly the document-to-markdown flow.

## Quick start (local)

```bash
uv sync
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
# or: uv run ppocr-docscan
```

### OCR a document

```bash
curl -s -F "file=@samples/ktp_ohim.png" http://localhost:8000/v1/ocr | jq -r .markdown

```

### Endpoints

| Method | Path       | Description                                  |
| ------ | ---------- | -------------------------------------------- |
| GET    | `/`        | Service info                                 |
| GET    | `/healthz` | Liveness                                     |
| POST   | `/v1/ocr`  | Multipart `file` (image/PDF) → markdown JSON |

`POST /v1/ocr` response:

```json
{
  "markdown": "...",
  "pages": [{ "page": 1, "markdown": "..." }],
  "meta": {
    "engine": "onnxruntime",
    "device": "cpu",
    "model_tier": "tiny",
    "n_pages": 1
  }
}
```

## Configuration (env)

| Var                            | Default        | Notes                                                                        |
| ------------------------------ | -------------- | ---------------------------------------------------------------------------- |
| `ENGINE`                       | `onnxruntime`  | `onnxruntime` \| `paddle_static` \| `paddle_dynamic`                         |
| `DEVICE`                       | `cpu`          | `cpu` \| `gpu:0`                                                             |
| `MODEL_TIER`                   | `tiny`         | `tiny` \| `small` \| `medium` (PP-OCRv6 det+rec)                             |
| `OCR_LANG`                     | `en`           | Indonesian (Latin script) is covered by `en`                                 |
| `PDF_RENDER_SCALE`             | `1.5`          | PDF render scale: `1.0`=72dpi fast/lossy, `1.5`=balanced, `2.0`=144dpi sharp |
| `MAX_IMAGE_DIM`                | `2000`         | Downscale images so the longest side ≤ this (0 = no cap)                     |
| `TEXT_DET_LIMIT_SIDE_LEN`      | `0`            | OCR detection input side cap (0 = engine default)                            |
| `USE_TABLE_RECOGNITION`        | `true`         | Keep ON to read tables as markdown                                           |
| `USE_DOC_ORIENTATION_CLASSIFY` | `false`        | Auto-rotate pages (0/90/180/270)                                             |
| `USE_DOC_UNWARPING`            | `false`        | Curved-page unwarp (expensive)                                               |
| `USE_TEXTLINE_ORIENTATION`     | `false`        | Flip upside-down text lines                                                  |
| `USE_CHART_RECOGNITION`        | `false`        | Parse charts (expensive)                                                     |
| `USE_SEAL_RECOGNITION`         | `false`        | Read round seals/stamps                                                      |
| `USE_REGION_DETECTION`         | `false`        | Extra region detection pass                                                  |
| `USE_FORMULA_RECOGNITION`      | `false`        | Disabled automatically on the ONNX path                                      |
| `HOST` / `PORT`                | `0.0.0.0:8000` | Bind address                                                                 |
| `MAX_FILE_MB`                  | `25`           | Upload size limit                                                            |
| `MAX_PAGES`                    | `50`           | Page cap per request                                                         |

See [`.env.example`](.env.example).

### GPU

```bash
uv sync --extra gpu
DEVICE=gpu:0 uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker build -t ppocr-docscan .
docker run -p 8000:8000 ppocr-docscan
```

## Benchmark

`benchmark.py` measures engine load time, per-document latency, time/page, and throughput across all samples. It reuses the server's env config, so you can sweep tiers/engines/devices by changing env vars.

```bash
# default: all samples, 3 warm iters (1 cold run reported separately)
uv run python benchmark.py

# compare model tiers
MODEL_TIER=small uv run python benchmark.py
MODEL_TIER=medium uv run python benchmark.py
```

Results are printed as a table and written to `output/benchmark_<engine>_<tier>_<device>.{md,json}`.

Sample run — `ENGINE=onnxruntime DEVICE=cpu MODEL_TIER=tiny` with **fast defaults** (Apple M2 Pro):

Engine load (one-time): **4.4 s**.

## Performance

Defaults are tuned for **speed** (sub-pipelines off, `PDF_RENDER_SCALE=1.5`, image downscale). The biggest lever is `PDF_RENDER_SCALE` — pixel count scales quadratically, so small drops yield large speedups on PDFs.

Quick presets:

```bash
# balanced (default): tables kept, ~1.5x faster than v0.1
PDF_RENDER_SCALE=1.5 uv run uvicorn app.main:app

# max speed for clean digital PDFs (accept more OCR noise)
PDF_RENDER_SCALE=1.0 uv run uvicorn app.main:app

# max accuracy (re-enable everything)
PDF_RENDER_SCALE=2.0 MAX_IMAGE_DIM=0 MODEL_TIER=small \
  USE_DOC_ORIENTATION_CLASSIFY=true USE_TEXTLINE_ORIENTATION=true \
  USE_CHART_RECOGNITION=true USE_SEAL_RECOGNITION=true \
  uv run uvicorn app.main:app
```

To benchmark any preset: `uv run python benchmark.py`.

## Triton (GPU offload)

PaddleOCR has **no native Triton backend**, so this project hosts the whole
PP-StructureV3 pipeline as a **single Triton model** (Python backend) on the GPU.
All of PaddleX's layout/table/markdown logic is reused — you are not reimplementing
the pipeline; Triton just hosts and schedules it on the A10G.

- Build & run the Triton server, then point the FastAPI app at it:

  ```bash
  # 1) GPU box (A10G): run the pipeline as a Triton model
  docker build -f triton/Dockerfile.triton -t ppocr-docscan-triton .
  docker run --gpus all -p 8000:8000 -v "$PWD/triton/models:/models" \
    -e DEVICE=gpu:0 ppocr-docscan-triton \
    tritonserver --model-repository=/models

  # 2) anywhere (CPU box): FastAPI becomes a thin Triton client
  uv sync --extra triton
  BACKEND=triton TRITON_URL=<gpu-host>:8000 uv run uvicorn app.main:app --port 8000
  ```

- `POST /v1/ocr` returns the identical `{markdown, pages, meta}` JSON; `GET /healthz`
  reports Triton liveness. Expect ~2–3× lower latency vs CPU.
- See [`triton/README.md`](triton/README.md) for the I/O contract, direct-curl test,
  and concurrency scaling.

## Project layout

```
app/
├── main.py           # FastAPI app, POST /v1/ocr -> markdown
├── engine.py         # Thread-safe PPStructureV3 singleton (lazy-loaded, BACKEND=local)
├── converter.py      # dispatch: local engine vs Triton client -> markdown (multi-page concat)
├── triton_client.py  # Triton HTTP/gRPC client (BACKEND=triton)
└── config.py         # Env-driven settings + model-tier mapping
benchmark.py          # Latency/throughput benchmark across samples
triton/               # Triton model repo (config.pbtxt + Python backend) + GPU Dockerfile
samples/          # Provided test documents
```
