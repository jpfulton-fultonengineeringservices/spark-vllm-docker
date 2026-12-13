#!/usr/bin/env bash
# Verify and apply the three vLLM patches to the installed vllm package. Run it
# inside the container. Running it twice is safe: an applied patch is detected
# and skipped.
#
# The qwen4 image ships no git (docker/Dockerfile.qwen4: "rsync and git are
# unused by the mods these recipes ship"), so this driver uses patch(1) with
# -p1 from the vllm package directory instead of PR #477's git-apply/apt-install
# path. The diffs carry package-relative a/ b/ paths -- the same layout
# JDLondon7/qwen4-dflash-spark's reference patch uses ("Apply from the vllm
# package directory: patch -p1").
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
site=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent)')
(cd "$p" && sha256sum --quiet -c SHA256SUMS)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# The repo's diff files may lack a trailing newline; GNU patch warns (or fails
# a short hunk) on an unterminated final line, so normalize a temp copy before
# applying. SHA256SUMS pins the repo bytes, not the normalized copies.
#
# Per-patch already-applied detection compares the installed target file
# against the pinned post-patch hash in replay.sha256 -- no interactive
# `patch -R` prompts in the launch log, and a launch interrupted BETWEEN
# patches self-heals on the next run. A file left mid-patch by an interrupted
# `patch` fails the forward dry-run loudly instead of being repaired;
# container recreation (the normal recovery) starts from a fresh tree.
target_of() {
    case "$1" in
        allowlist)       echo "model_executor/models/config.py" ;;
        block-input-tap) echo "models/qwen4_exp/nvidia/model.py" ;;
        ring-cap)        echo "models/qwen4_exp/common/qsa_indexer.py" ;;
        *) echo "unknown patch $1" >&2; exit 1 ;;
    esac
}
apply_one() {
    local name=$1 target
    target=$(target_of "$name")
    sed -e '$a\' "$p/$name.diff" > "$tmp/$name.diff"
    if [ "$(cd "$site" && sha256sum "$target" | cut -d' ' -f1)" = "$(awk -v t="$target" '$2 == t { print $1 }' "$p/replay.sha256")" ]; then
        echo "$name already applied"
        return 0
    fi
    if ! (cd "$site" && patch -p1 --dry-run --silent < "$tmp/$name.diff" 2>/dev/null); then
        echo "$name does not apply cleanly to this vllm build" >&2
        exit 1
    fi
    (cd "$site" && patch -p1 --silent < "$tmp/$name.diff")
    echo "$name applied"
}
apply_one allowlist
apply_one block-input-tap
apply_one ring-cap
(cd "$site" && sha256sum --quiet -c "$p/replay.sha256")
echo "All three patches verified and applied."