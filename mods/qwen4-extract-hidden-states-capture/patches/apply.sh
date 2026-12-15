#!/usr/bin/env bash
# Verify and apply the two capture patches to the installed vllm package.
# Run inside the capture container. Idempotent: applied patches detected + skipped.
#
# Two-patch variant of mods/qwen4-dflash2/patches/apply.sh. The qwen4 image ships
# no git, so the driver uses patch(1) -p1 against the vllm package dir. Diffs carry
# package-relative a/ b/ paths.
#
#   capture-allowlist    -> model_executor/models/config.py
#       admits extract_hidden_states to the Qwen4Exp speculative allowlist
#       (stock allows only {mtp, ngram, ngram_gpu}).
#   capture-model-mixin  -> models/qwen4_exp/nvidia/model.py
#       makes Qwen4ExpModel inherit EagleModelMixin and threads aux_hidden_states
#       through the decoder layers, so set_eagle3_aux_hidden_state_layers can
#       attach the tapped layers. WITHOUT this, extract_hidden_states dies with
#       "Model instance must inherit from EagleModelMixin to set auxiliary layers".
#
# Both diffs are anchored on the STOCK image (the capture recipe does not apply
# mods/qwen4-dflash2, so its container has the unpatched tree).
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
site=$(python3 -c 'import importlib.util, pathlib; from importlib.util import find_spec; print(pathlib.Path(find_spec("vllm").origin).parent)')

# 1. Verify repo patch bytes.
(cd "$p" && sha256sum --quiet -c SHA256SUMS)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

target_of() {
  case "$1" in
    capture-allowlist)   echo "model_executor/models/config.py" ;;
    capture-model-mixin) echo "models/qwen4_exp/nvidia/model.py" ;;
    *) echo "unknown patch: $1" >&2; exit 1 ;;
  esac
}

apply_one() {
  local name=$1
  local target; target=$(target_of "$name")
  # Per-patch idempotency: compare installed target against the pinned post-patch
  # hash in replay.sha256 (sha256sum -c convention "<hash>  <path>").
  local expected installed
  expected=$(awk -v t="$target" '$2==t {print $1}' "$p/replay.sha256")
  installed=$(cd "$site" && sha256sum "$target" | awk '{print $1}')
  if [ "$installed" = "$expected" ]; then
    echo "$name already applied (skip)"
    return 0
  fi
  # Normalize trailing newline (repo diffs may lack it; GNU patch warns or fails
  # on a short final hunk). SHA256SUMS pins repo bytes, not the normalized copy.
  sed -e '$a\' "$p/$name.diff" > "$tmp/$name.diff"
  if ! (cd "$site" && patch -p1 --dry-run --silent < "$tmp/$name.diff") 2>/dev/null; then
    echo "patch $name does not apply cleanly to vllm build" >&2
    exit 1
  fi
  (cd "$site" && patch -p1 --silent < "$tmp/$name.diff")
  echo "$name applied"
}

apply_one capture-allowlist
apply_one capture-model-mixin

# Final verification: both patched files match their pinned post-patch hashes.
(cd "$site" && sha256sum --quiet -c "$p/replay.sha256")
echo "Capture patches verified and applied."