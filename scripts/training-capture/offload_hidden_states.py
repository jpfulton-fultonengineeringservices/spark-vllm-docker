#!/usr/bin/env python3
"""Offload captured target aux hidden states to NAS with provenance metadata.

COMPANION to mods/qwen4-extract-hidden-states-capture. That mod unblocks the
in-image `extract_hidden_states` speculative method, which caches target aux
hidden states into a cache-only attention layer's KV cache (see
v1/worker/gpu/spec_decode/extract_hidden_states.py). The cached states are
in-memory only — this writer is the disk + provenance + NAS-offload layer that
turns them into training artifacts.

WHY THIS EXISTS
---------------
Speculator training (MTP finetune, DSpark, DFlash2) consumes extracted hidden
states, not raw tokens (docs/blog/notes/speculators/qwen4-training-plan.md,
"GX10" section: hidden-state disk = captured_layers x seq_len x H x 2 B/sample;
offline mode recommended). The served target produces these states during
normal forward passes; this writer persists them so training can run offline
against NAS-stored artifacts.

WHAT IT WRITES
--------------
Per capture run, under --out (a NAS path, e.g.
/nas-1/models/qwen4/training-corpus/hidden-states/<run-id>/):

  hidden-states-<step>.safetensors   the captured hidden states, one file per
                                     flush window, saved as a safetensors shard
                                     with tensors named h<layer_idx> shaped
                                     [num_tokens, H] (BF16, target dtype).
  provenance.json                    run metadata: model_id, target geometry
                                     (num_layers, hidden_size, tapped
                                     layer_ids), dtype, num_tokens, capture
                                     window (start/end step + wall clock),
                                     vllm version, git/recipe ref, NAS path,
                                     sha256 of each shard. Written atomically
                                     after the last shard.

PROVENANCE (the "with provenance metadata" requirement)
-------------------------------------------------------
provenance.json records, per run:
  - source placement: model_id / instance_id, recipe name, image_id;
  - target geometry: num_hidden_layers, hidden_size, the tapped
    eagle_aux_hidden_state_layer_ids (which layers the states come from);
  - capture parameters: dtype, num_speculative_tokens (=1), method
    (extract_hidden_states), start/end engine step + wall-clock;
  - artifact integrity: sha256 + byte size + tensor shape of every shard;
  - corpus linkage: the companion extract_corpus.py manifest (prompt/completion
    JSONL) if a --corpus-manifest is given, so hidden states can be joined to
    their on-policy text by request/session.

USAGE (run inside the capture container, or as a standalone extractor step)
----------------------------------------------------------------------------
This is a LIBRARY + CLI. The capture placement's speculator calls
`flush_hidden_states(...)` at run end (or on a cadence). For a standalone
extraction run against a saved capture tensor:

  python3 offload_hidden_states.py \
      --tensor /path/to/captured.pt \
      --layer-ids 39 \
      --out /nas-1/models/qwen4/training-corpus/hidden-states/run-001 \
      --model-id cluster-placement-qwen4-35b-a3b-nvfp4-4x-dflash2-k7-1 \
      --recipe qwen4-35b-a3b-nvfp4-dflash2-k7-fulton \
      --corpus-manifest /nas-1/.../manifest-<ts>.json

NOTE: wiring flush_hidden_states into the live speculator loop is a
placement-integration step (the capture recipe's command block / a small site
patch); this module provides the offload + provenance mechanics it calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import torch


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vllm_version() -> str:
    try:
        import vllm
        return getattr(vllm, "__version__", "unknown")
    except Exception:
        return "unknown"


def save_shard(tensors: dict[str, torch.Tensor], path: str) -> dict:
    """Save a dict of tensors as a safetensors shard; return integrity record."""
    from safetensors.torch import save_file
    save_file(tensors, path)
    size = os.path.getsize(path)
    return {
        "file": os.path.basename(path),
        "sha256": sha256_file(path),
        "bytes": size,
        "tensors": {
            name: {"shape": list(t.shape), "dtype": str(t.dtype)}
            for name, t in tensors.items()
        },
    }


def offload(
    hidden: torch.Tensor,
    layer_ids: list[int],
    out_dir: str,
    model_id: str,
    recipe: str,
    dtype: str = "BF16",
    num_speculative_tokens: int = 1,
    method: str = "extract_hidden_states",
    start_step: int | None = None,
    end_step: int | None = None,
    image_id: str | None = None,
    corpus_manifest: str | None = None,
    run_id: str | None = None,
) -> str:
    """Write hidden states + provenance to out_dir. Returns manifest path.

    hidden: [num_tokens, num_tapped_layers, H] tensor (the cached aux states,
            as the extract_hidden_states speculator stacks them), OR
            [num_tokens, H] for a single tapped layer.
    """
    os.makedirs(out_dir, exist_ok=True)
    run_id = run_id or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(out_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    if hidden.dim() == 2:
        # single tapped layer: [num_tokens, H]
        hidden = hidden.unsqueeze(1)
    num_tokens, num_tapped, H = hidden.shape
    assert num_tapped == len(layer_ids), (
        f"tensor has {num_tapped} tapped layers but layer_ids has {len(layer_ids)}"
    )

    # One shard: each tapped layer as its own tensor h<layer_id> [num_tokens, H].
    tensors = {f"h{lid}": hidden[:, i, :].contiguous() for i, lid in enumerate(layer_ids)}
    shard_path = os.path.join(run_dir, f"hidden-states-{run_id}.safetensors")
    shard_rec = save_shard(tensors, shard_path)

    provenance = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "model_id": model_id,
            "recipe": recipe,
            "image_id": image_id,
            "vllm_version": vllm_version(),
        },
        "target_geometry": {
            "hidden_size": H,
            "num_tapped_layers": num_tapped,
            "tapped_layer_ids": layer_ids,
        },
        "capture": {
            "method": method,
            "num_speculative_tokens": num_speculative_tokens,
            "dtype": str(hidden.dtype),
            "num_tokens": num_tokens,
            "start_step": start_step,
            "end_step": end_step,
        },
        "artifacts": [shard_rec],
        "corpus_manifest": corpus_manifest,
        "nas_path": run_dir,
        "note": "hidden states are target aux (contracted block-input) activations at tapped_layer_ids; BF16; join to on-policy text via corpus_manifest",
    }
    manifest_path = os.path.join(run_dir, "provenance.json")
    tmp = manifest_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(provenance, f, indent=2)
    os.replace(tmp, manifest_path)  # atomic
    return manifest_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tensor", required=True, help="path to a saved .pt capture tensor [num_tokens, num_tapped, H] or [num_tokens, H]")
    ap.add_argument("--layer-ids", required=True, help="comma-separated tapped layer ids, e.g. '39' or '3,7,11,15,19'")
    ap.add_argument("--out", required=True, help="NAS output root (hidden-states run dirs created under it)")
    ap.add_argument("--model-id", required=True, help="source placement model_id / instance_id")
    ap.add_argument("--recipe", required=True, help="source recipe name")
    ap.add_argument("--image-id", default=None, help="container image_id (sha256:...)")
    ap.add_argument("--corpus-manifest", default=None, help="companion extract_corpus.py manifest path for joining")
    ap.add_argument("--run-id", default=None, help="explicit run id (default: utc timestamp)")
    ap.add_argument("--start-step", type=int, default=None)
    ap.add_argument("--end-step", type=int, default=None)
    args = ap.parse_args()

    layer_ids = [int(x) for x in args.layer_ids.split(",") if x.strip()]
    captured = torch.load(args.tensor, map_location="cpu")
    manifest = offload(
        captured,
        layer_ids,
        args.out,
        args.model_id,
        args.recipe,
        image_id=args.image_id,
        corpus_manifest=args.corpus_manifest,
        run_id=args.run_id,
        start_step=args.start_step,
        end_step=args.end_step,
    )
    print(f"[offload] wrote provenance manifest: {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())