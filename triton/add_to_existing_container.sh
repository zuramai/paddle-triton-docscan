#!/usr/bin/env bash
#
# Add the `pp_structurev3` model to an ALREADY-RUNNING Triton container.
# - Does NOT rebuild any image, does NOT restart Triton, does NOT touch other models.
# - Installs the Python deps into the running container (ephemeral; see PERSIST note).
# - Copies the model into the container's model repository and loads only this model.
#
# Usage:
#   ./triton/add_to_existing_container.sh <container> [options]
#
# Options:
#   --repo <path>        override the --model-repository path (auto-detected otherwise)
#   --http-port <port>   in-container Triton HTTP port (default 8000)
#   --no-install         skip `pip install` (if paddleocr is already in the container)
#   --load-timeout <sec> time to wait for first load / model download (default 900)

set -euo pipefail

CONTAINER="${1:-}"
if [[ -z "$CONTAINER" || "${1:-}" == "--"* ]]; then
  echo "Usage: $0 <triton-container> [--repo <path>] [--http-port 8000] [--no-install] [--load-timeout 900]"
  exit 1
fi
shift

REPO=""; HTTP_PORT=8000; INSTALL=1; LOAD_TIMEOUT=900
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)          REPO="$2"; shift 2;;
    --http-port)     HTTP_PORT="$2"; shift 2;;
    --no-install)    INSTALL=0; shift;;
    --load-timeout)  LOAD_TIMEOUT="$2"; shift 2;;
    *) echo "Unknown option: $1"; exit 1;;
  esac
done

MODEL_NAME="pp_structurev3"
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # repository root
SRC_MODEL="$HERE/triton/models/$MODEL_NAME"
PIP_INSTALL="pip install --no-cache-dir paddleocr>=3.7 \"paddlex[ocr]>=3.7,<3.8\" \"onnxruntime-gpu>=1.17\" Pillow>=10.0 pypdfium2>=4.30"

log() { echo ">> $*"; }

[[ -d "$SRC_MODEL" ]] || { echo "Model dir not found: $SRC_MODEL"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || { echo "Container not running: $CONTAINER"; docker ps --format '{{.Names}}\t{{.Image}}'; exit 1; }

log "container: $CONTAINER"

# --- 1. Detect --model-repository and --model-control from the live container ---
if [[ -z "$REPO" ]]; then
  META=$(docker inspect --type=container "$CONTAINER" | python3 - - <<'PY'
import json, sys
d = json.load(sys.stdin)[0]
toks = (d.get("Args") or []) + ((d.get("Config") or {}).get("Cmd") or [])
repo, mode = "", "explicit"
i = 0
while i < len(toks):
    a = toks[i]
    if a == "--model-repository":      repo = toks[i+1]; i += 2; continue
    if a.startswith("--model-repository="): repo = a.split("=",1)[1]; i += 1; continue
    if a == "--model-control":         mode = toks[i+1]; i += 2; continue
    if a.startswith("--model-control="):   mode = a.split("=",1)[1]; i += 1; continue
    i += 1
print(json.dumps({"repo": repo, "mode": mode}))
PY
)
  REPO=$(python3 -c "import json,sys;print(json.loads('''$META''')['repo'])")
  MODE=$(python3 -c "import json,sys;print(json.loads('''$META''')['mode'])")
else
  MODE="(forced repo; mode unknown)"
fi
[[ -n "$REPO" ]] || { echo "Could not detect --model-repository. Pass it with --repo <path>"; exit 1; }
log "model repository: $REPO"
log "model control:    $MODE"

# --- 2. Install Python deps into the running container (non-disruptive) ---
if [[ "$INSTALL" -eq 1 ]]; then
  log "installing Python deps into container (paddleocr, paddlex[ocr], onnxruntime-gpu, ...) ..."
  log "(this is ephemeral — see PERSIST note at the end of this script)"
  if ! docker exec -i "$CONTAINER" bash -lc "$PIP_INSTALL"; then
    echo "pip install failed. If your container lacks build tools or the wheel is incompatible with its CUDA, install manually, then re-run with --no-install."
    exit 1
  fi
else
  log "skipping pip install (--no-install)"
fi

# --- 3. Copy the model into the container's repository (works for bind-mounts too) ---
log "copying $MODEL_NAME into $REPO ..."
docker exec "$CONTAINER" mkdir -p "$REPO/$MODEL_NAME/1"
docker cp "$SRC_MODEL/config.pbtxt" "$CONTAINER:$REPO/$MODEL_NAME/config.pbtxt"
docker cp "$SRC_MODEL/1/model.py"   "$CONTAINER:$REPO/$MODEL_NAME/1/model.py"

# --- 4. Load the model (explicit mode: via model-control API; poll mode: wait) ---
exec_in() { docker exec "$CONTAINER" python3 -c "$1"; }

if [[ "$MODE" == "poll" ]]; then
  log "model-control=poll: Triton will auto-load within its poll interval; waiting..."
else
  log "triggering load via model-control API (other models untouched) ..."
  exec_in "
import urllib.request
req = urllib.request.Request('http://localhost:$HTTP_PORT/v2/repository/models/$MODEL_NAME/load',
                             method='POST', data=b'{}', headers={'Content-Type':'application/json'})
try:
    urllib.request.urlopen(req, timeout=30); print('  load request accepted')
except Exception as e:
    print('  load note:', str(e)[:200])
" || true
fi

# --- 5. Poll until READY (first load downloads ~1.1 GB of models) ---
log "waiting for READY (timeout ${LOAD_TIMEOUT}s; first run downloads ~1.1 GB) ..."
deadline=$(( $(date +%s) + LOAD_TIMEOUT ))
status=""
while :; do
  status=$(exec_in "
import urllib.request
try:
    print(urllib.request.urlopen('http://localhost:$HTTP_PORT/v2/models/$MODEL_NAME/ready', timeout=5).read().decode())
except Exception as e:
    print('unavailable')
" 2>/dev/null || echo "unavailable")
  if echo "$status" | grep -qi "true"; then
    echo; log "READY: $MODEL_NAME is live on $CONTAINER"
    log "test: curl -X POST .../v2/repository/models/$MODEL_NAME/infer (see triton/README.md)"
    exit 0
  fi
  printf '.'
  [[ $(date +%s) -ge $deadline ]] && break
  sleep 5
done

echo; echo "!! Timed out waiting for READY. Recent Triton logs:"
docker logs --tail 40 "$CONTAINER" 2>&1 | tail -40 || true
echo
echo "Common causes:"
echo "  - Missing dep: re-run without --no-install"
echo "  - CUDA mismatch: ensure onnxruntime-gpu matches the container's CUDA (Triton 24.x = CUDA 12)"
echo "  - Out of GPU memory: check 'nvidia-smi' inside the container"
exit 1

# PERSIST: `docker exec pip install` changes are lost if the container is recreated.
# To persist WITHOUT disrupting the running container:
#   docker commit <container> <registry>/<image>:<tag>   # snapshot the now-augmented container
# ...then update your deployment to use that image on the NEXT maintenance window.
# The currently running container is unaffected by the commit.
