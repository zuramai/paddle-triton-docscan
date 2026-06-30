# Triton deployment (GPU)

Run the **PP-StructureV3 pipeline as a single Triton model** (Python backend) on your
A10G. The FastAPI app (or any client) then becomes a thin Triton client.

Two ways to run it:

- **[A. Add to an EXISTING running Triton container](#a-add-to-an-existing-running-container)** _(no rebuild, no restart, other models untouched)_ — recommended when you already run Triton.
- **[B. Stand up a fresh Triton image](#b-stand-up-a-fresh-triton-image)** — for a dedicated instance.

```
triton/
├── add_to_existing_container.sh            # one-shot: live-install into a running container
├── Dockerfile.triton                       # fresh Triton image + paddleocr + onnxruntime-gpu
└── models/
    └── pp_structurev3/
        ├── config.pbtxt                    # Python backend, 1 uint8 input / 2 uint8 outputs
        └── 1/
            └── model.py                    # loads PPStructureV3(device="gpu:0") once, returns markdown
```

## A. Add to an EXISTING running container

No image rebuild, no Triton restart, no impact on your other models. The helper
script (1) `pip install`s the Python deps into the live container via `docker exec`,
(2) copies the model into the container's `--model-repository`, and (3) loads **only**
`pp_structurev3` via the model-control API (or waits, in poll mode).

```bash
# run on a host that can reach your Triton container (needs `docker`)
./triton/add_to_existing_container.sh <your-triton-container>
```

Options: `--repo <path>` (force repo path), `--http-port 8000` (in-container HTTP port),
`--no-install` (skip pip if paddleocr is already present), `--load-timeout 900` (first
load downloads ~1.1 GB of models, so allow time).

What happens under the hood (do it manually if you prefer):

```bash
C=<your-triton-container>
# 1) deps into the running container (other models keep serving)
docker exec -i "$C" bash -lc 'pip install --no-cache-dir paddleocr>=3.7 "paddlex[ocr]>=3.7,<3.8" "onnxruntime-gpu>=1.17" Pillow pypdfium2'
# 2) drop the model into the repo Triton was started with
docker exec "$C" mkdir -p /models/pp_structurev3/1          # use your real --model-repository path
docker cp triton/models/pp_structurev3/config.pbtxt "$C":/models/pp_structurev3/config.pbtxt
docker cp triton/models/pp_structurev3/1/model.py   "$C":/models/pp_structurev3/1/model.py
# 3) load ONLY this model (explicit mode); skip if you run --model-control=poll
curl -s -X POST "http://<triton-host>:8000/v2/repository/models/pp_structurev3/load"
# 4) check ready (returns true once loaded)
curl -s "http://<triton-host>:8000/v2/models/pp_structurev3/ready"
```

**Persistence:** `docker exec pip install` writes to the container's ephemeral layer and
is lost if the container is recreated. To capture it **without disrupting the running
container**, snapshot it for use at your next maintenance window:

```bash
docker commit "$C" your-registry/tritonserver:paddleocr
```

The live container is unaffected by the commit; just point your deployment at the new
image on the next recreate.

**GPU memory:** the model shares GPU 0 with your other models and needs ~1–2 GB. Check
`docker exec "$C" nvidia-smi` before/after loading. To pin it elsewhere, edit
`instance_group.gpus` in `config.pbtxt`.

## B. Stand up a fresh Triton image

```bash
docker build -f triton/Dockerfile.triton -t ppocr-docscan-triton .

docker run --gpus all -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$PWD/triton/models:/models" \
  -e DEVICE=gpu:0 -e MODEL_TIER=tiny -e OCR_LANG=en \
  ppocr-docscan-triton \
  tritonserver --model-repository=/models --http-port=8000 --grpc-port=8001
```

First start downloads ~1.1 GB of models into the container (~`/root/.paddlex`).
Mount `-v paddlex-cache:/root/.paddlex` to persist them across restarts.

## Contract

|        | name       | type         | dims   | meaning                              |
| ------ | ---------- | ------------ | ------ | ------------------------------------ |
| input  | `file`     | `TYPE_UINT8` | `[-1]` | raw PDF/image bytes                  |
| output | `markdown` | `TYPE_UINT8` | `[-1]` | utf-8 Markdown bytes                 |
| output | `result`   | `TYPE_UINT8` | `[-1]` | utf-8 JSON `{markdown, pages, meta}` |

`max_batch_size: 0` (variable-length byte tensors). One model instance on GPU 0;
inference is serialized under a lock. Raise `instance_group.count` for concurrency.

### Direct curl test (bypassing FastAPI)

```bash
# file -> uint8 payload, POST to Triton, decode the `result` JSON
python3 - <<'PY'
import numpy as np, tritonclient.http as tc, json, pathlib
c = tc.InferenceServerClient("localhost:8000")
b = pathlib.Path("samples/struk.jpg").read_bytes()
a = np.frombuffer(b, np.uint8)
inp = tc.InferInput("file", a.shape, "UINT8"); inp.set_data_from_numpy(a)
r = c.infer("pp_structurev3", [inp], [tc.InferRequestedOutput("result")])
print(json.loads(r.as_numpy("result").tobytes().decode())["markdown"][:500])
PY
```

## Point the FastAPI app at Triton

The app stays where it is; only inference moves to Triton. Set:

```bash
export BACKEND=triton
export TRITON_PROTOCOL=http          # or grpc
export TRITON_URL=<triton-host>:8000 # 8001 for grpc
export TRITON_MODEL=pp_structurev3
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`POST /v1/ocr` now proxies each upload to Triton and returns the identical
`{markdown, pages, meta}` JSON. `GET /healthz` reports Triton liveness.

## Notes & scaling

- **Speed:** `DEVICE=gpu:0` selects `CUDAExecutionProvider`; expect ~2-3x lower
  latency vs the CPU build (~0.4-0.6 s/page on an A10G).
- **Concurrency:** increase `instance_group.count` in `config.pbtxt` (more Python
  processes, each with its own `PPStructureV3` instance) up to GPU memory limits,
  or run multiple model instances across GPUs.
- **Accuracy presets:** the same env toggles work on the Triton container
  (`USE_DOC_ORIENTATION_CLASSIFY=true`, `MODEL_TIER=small`, etc.).
- **This reuses all of PaddleX's layout/table/markdown logic** — you are _not_
  reimplementing the pipeline; Triton just hosts and schedules it.
