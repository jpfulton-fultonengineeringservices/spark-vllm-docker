#!/usr/bin/env bash
# Verify and apply the live-capture patch to the installed vllm package.
# Run inside the serving container. Idempotent: applied patch detected + skipped.
#
# Single-patch variant of mods/qwen4-dflash2/patches/apply.sh. The qwen4 image
# ships no git, so the driver uses patch(1) -p1 against the vllm package dir.
# The diff carries package-relative a/ b/ paths.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
site=$(python3 -c 'import importlib.util, pathlib; from importlib.util import find_spec; print(pathlib.Path(find_spec("vllm").origin).parent)')

# 1. Verify repo patch bytes.
(cd "$p" && sha256sum --quiet -c SHA256SUMS)

target="v1/worker/gpu/model_runner.py"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# 2. Idempotency: if the installed target already matches the pinned post-patch
#    hash, the patch is applied -- skip. replay.sha256 is in sha256sum -c
#    convention: "<hash>  <target-path>".
expected=$(awk -v t="$target" '$2==t {print $1}' "$p/replay.sha256")
installed=$(cd "$site" && sha256sum "$target" | awk '{print $1}')
if [ "$installed" = "$expected" ]; then
  echo "live-capture already applied (skip)"
  (cd "$site" && sha256sum --quiet -c "$p/replay.sha256")
  echo "Live-capture patch verified and applied."
  exit 0
fi

# 3. Normalize trailing newline (repo diffs may lack it; GNU patch warns or fails
#    on a short final hunk). SHA256SUMS pins repo bytes, not the normalized copy.
sed -e '$a\' "$p/live-capture.diff" > "$tmp/live-capture.diff"

# 4. Dry-run, then apply.
if ! (cd "$site" && patch -p1 --dry-run --silent < "$tmp/live-capture.diff") 2>/dev/null; then
  echo "patch live-capture does not apply cleanly to vllm build" >&2
  exit 1
fi
(cd "$site" && patch -p1 --silent < "$tmp/live-capture.diff")
echo "live-capture applied"

# 5. Final verification against the pinned post-patch hash.
(cd "$site" && sha256sum --quiet -c "$p/replay.sha256")
echo "Live-capture patch verified and applied."