#!/usr/bin/env bash
set -euo pipefail

# End-to-end build, verify, and serve helper for Agent-Venus-125BA6B-NVFP4 (DFlash-2 + MXFP8 + CSF) on GB10.
# All paths are configurable via environment variables; no internal hostnames or secrets are hardcoded.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$SCRIPT_DIR/work}"
RECIPES_VENV="${RECIPES_VENV:-/data/hyperflare/shared/recipes/.venv}"
PYTHON="${PYTHON:-$RECIPES_VENV/bin/python}"
HF_CLI="${HF_CLI:-$RECIPES_VENV/bin/hf}"
FLARE_BIN="${FLARE_BIN:-/usr/bin/flare}"

SOURCE_REPO="${SOURCE_REPO:-wzy2786/Agent-Venus-125BA6B-NVFP4}"
SOURCE_REV="${SOURCE_REV:-46dbe952f8f52e5c1db1a09f18079e6f26569c73}"
DRAFT_REPO="${DRAFT_REPO:-incoai/Qwen3.8-Flash-Next-DFlash2}"
DRAFT_REV="${DRAFT_REV:-a22a1744e85c17364dcc54a6a420af7135d4c7f6}"

SNAPSHOT_DIR="${SNAPSHOT_DIR:-$WORK_DIR/snapshot-fixed}"
OVERLAY_ROOT="${OVERLAY_ROOT:-$WORK_DIR/recipes_overlay}"
PROFILE_DIR="${PROFILE_DIR:-$WORK_DIR/dflash2-mxfp8-c6-256k-csf}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-agent-venus-125ba6b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8006}"

prepare_snapshot() {
  mkdir -p "$WORK_DIR" "$SNAPSHOT_DIR" "$OVERLAY_ROOT/hyperflare_recipes/recipes/qwen38"

  echo "[1/3] Downloading / locating source snapshot ($SOURCE_REPO@$SOURCE_REV)..."
  local raw_dir
  raw_dir="$("$PYTHON" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$SOURCE_REPO', revision='$SOURCE_REV'))
")"

  echo "[2/3] Creating zero-copy symlink overlay at $SNAPSHOT_DIR (patching ple_embedding_dtype=fp8)..."
  "$PYTHON" - "$raw_dir" "$SNAPSHOT_DIR" <<'PY'
import json, os, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    target = dst / item.name
    if item.name == "config.json":
        cfg = json.loads(item.read_text())
        cfg.setdefault("text_config", {})["ple_embedding_dtype"] = "fp8"
        target.write_text(json.dumps(cfg, indent=2) + "\n")
    else:
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(item.resolve(), target)
print("Snapshot overlay ready:", dst)
PY

  echo "[3/3] Creating isolated recipes_overlay and applying qwen38-checkpoint-and-ple.patch..."
  local orig_qwen38
  orig_qwen38="$("$PYTHON" -c "import hyperflare_recipes.recipes.qwen38 as m, pathlib; print(pathlib.Path(m.__file__).parent)")"
  cp "$orig_qwen38/checkpoint.py" "$orig_qwen38/ple.py" "$OVERLAY_ROOT/hyperflare_recipes/recipes/qwen38/"
  patch -d "$OVERLAY_ROOT" -p1 < "$SCRIPT_DIR/qwen38-checkpoint-and-ple.patch"
  echo "Isolated overlay ready at $OVERLAY_ROOT"
}

self_test() {
  SNAPSHOT_DIR="$SNAPSHOT_DIR" \
  RECIPES_OVERLAY_DIR="$OVERLAY_ROOT/hyperflare_recipes/recipes/qwen38" \
    "$PYTHON" "$SCRIPT_DIR/run_export.py" --self-test-template
}

ensure_config() {
  mkdir -p "$PROFILE_DIR"/{cores,kernels,staging,prefix}
  if [[ ! -f "$PROFILE_DIR/config.toml" ]]; then
    cat > "$PROFILE_DIR/config.toml" <<EOF
[server]
advertise = false

[paths]
core_cache = "$PROFILE_DIR/cores"
kernel_cache = "$PROFILE_DIR/kernels"
export_staging = "$PROFILE_DIR/staging"
prefix_cache = "$PROFILE_DIR/prefix"

[prefix_cache]
memory = "0"
disk_limit = "64G"
EOF
  fi
}

export_core() {
  ensure_config
  SNAPSHOT_DIR="$SNAPSHOT_DIR" \
  RECIPES_OVERLAY_DIR="$OVERLAY_ROOT/hyperflare_recipes/recipes/qwen38" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    "$PYTHON" "$SCRIPT_DIR/run_export.py" export qwen3.8-flash \
      --checkpoint "$SNAPSHOT_DIR" \
      --config "$PROFILE_DIR/config.toml" \
      --gpus 0 \
      --max-context-length 262144 \
      --max-concurrency 6 \
      --prefill-chunk-size 4096 \
      --speculative-method dflash2 \
      --draft-checkpoint "$DRAFT_REPO" \
      --draft-revision "$DRAFT_REV" \
      --online-mxfp8 \
      --online-mxfp8-scope all \
      --embedding-table-storage disk
}

latest_core() {
  find "$PROFILE_DIR/cores" -maxdepth 4 -type d -name "gb10-tp1-*" | sort | tail -n 1
}

plan_core() {
  local mem="${1:-100G}"
  local core
  core="$(latest_core)"
  "$FLARE_BIN" plan "$core" \
    --config "$PROFILE_DIR/config.toml" \
    --gpus 0 \
    --max-concurrency 6 \
    --memory-limit "$mem" \
    --embedding-table-storage disk \
    --embedding-table-cache-size 5G \
    --publisher-keys "$PROFILE_DIR/development-publisher.json"
}

serve_core() {
  local mem="${1:-100G}"
  local core
  core="$(latest_core)"
  exec "$FLARE_BIN" run "$core" \
    --config "$PROFILE_DIR/config.toml" \
    --gpus 0 \
    --host "$HOST" --port "$PORT" \
    --no-advertise \
    --served-model-name "$SERVED_MODEL_NAME" \
    --max-concurrency 6 \
    --memory-limit "$mem" \
    --embedding-table-storage disk \
    --embedding-table-cache-size 5G \
    --prefix-cache-disk "$PROFILE_DIR/prefix" \
    --prefix-cache-disk-limit 64G \
    --verify-weights \
    --publisher-keys "$PROFILE_DIR/development-publisher.json" \
    --trust-store "$PROFILE_DIR/trust.toml"
}

smoke_test() {
  "$PYTHON" "$SCRIPT_DIR/smoke.py" "http://${HOST}:${PORT}" "$SERVED_MODEL_NAME"
}

case "${1:-}" in
  prepare-snapshot) prepare_snapshot ;;
  self-test)        self_test ;;
  export)           export_core ;;
  plan)             plan_core "${2:-100G}" ;;
  serve)            serve_core "${2:-100G}" ;;
  smoke)            smoke_test ;;
  *)
    echo "Usage: $0 {prepare-snapshot|self-test|export|plan [MEM]|serve [MEM]|smoke}"
    exit 1
    ;;
esac
