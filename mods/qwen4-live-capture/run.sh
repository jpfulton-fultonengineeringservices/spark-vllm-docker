#!/bin/bash
# Verify the SHA-256 of every file in patches/, apply the live-capture patch,
# and write the capture config file the worker reads as an env fallback.
#
# WHY THE CONFIG FILE: vLLM's spawned TP worker processes do NOT inherit the
# recipe env (observed live: the worker's /proc/<pid>/environ lacks QWEN4_CAPTURE_*
# entirely, while the parent vllm process has them). The capture hook runs in the
# worker, so an env-only gate silently no-ops there. This script runs in-container
# with the FULL recipe env (before launch), so it writes the capture config to a
# fixed path the worker can read regardless of env inheritance.
set -euo pipefail
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Apply the vLLM patch (idempotent).
bash "$MOD_DIR/patches/apply.sh"

# Write the capture config the worker falls back to. Only when capture is enabled
# (QWEN4_CAPTURE_DIR set in this in-container env). The writer path is this mod's
# bundled module; the worker reads it via QWEN4_CAPTURE_WRITER or this file.
if [ -n "${QWEN4_CAPTURE_DIR:-}" ]; then
  CFG="$MOD_DIR/capture-config.json"
  python3 - "$CFG" <<'PY'
import json, os, sys
cfg = {
    "out_root": os.environ.get("QWEN4_CAPTURE_DIR", ""),
    "layer_ids": [int(x) for x in os.environ.get("QWEN4_CAPTURE_LAYER_IDS", "39").split(",") if x.strip()],
    "model_id": os.environ.get("FES_WEIGHTS_SLUG", ""),
    "recipe": os.environ.get("QWEN4_CAPTURE_RECIPE", ""),
    "image_id": os.environ.get("QWEN4_CAPTURE_IMAGE_ID", ""),
    "writer": os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "live_capture_writer.py"),
}
with open(sys.argv[1], "w") as f:
    json.dump(cfg, f, indent=2)
print(f"[qwen4-live-capture] wrote capture config: {sys.argv[1]} out_root={cfg['out_root']}")
PY
else
  echo "[qwen4-live-capture] QWEN4_CAPTURE_DIR unset -- capture inert, no config written"
fi