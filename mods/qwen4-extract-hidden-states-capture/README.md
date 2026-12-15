# qwen4-extract-hidden-states-capture

Admits the in-image `extract_hidden_states` speculative-decoding method to the
Qwen4Exp target so a **dedicated capture placement** can offload target aux
hidden states to disk for speculator training (MTP finetune / DSpark / DFlash2).

## Why

The live qwen4 image (vLLM dev26393) ships `extract_hidden_states` as a
first-class capture method:

- `model_executor/models/registry.py:681` registers `ExtractHiddenStatesModel`.
- `v1/worker/gpu/spec_decode/extract_hidden_states.py` implements the speculator:
  it caches target aux hidden states into a cache-only attention layer's KV
  cache and returns always-accepted draft tokens (`proposes_draft_tokens=False`,
  `uses_aux_hidden_states=True`). Requires `k=1`, greedy, and
  `eagle_aux_hidden_state_layer_ids` set.

But the Qwen4Exp target allowlist in `model_executor/models/config.py` admits
only `{mtp, ngram, ngram_gpu, dflash}` and raises `NotImplementedError` for
anything else — so `extract_hidden_states` is **blocked** for this target.

This mod adds `"extract_hidden_states"` to that allowlist — the exact analogue
of `mods/qwen4-dflash2/patches/allowlist.diff` (which added `"dflash"`). One
line of substance.

## Scope / safety

- **Capture method only.** `k=1`, greedy, no draft tokens proposed. It does not
  change serving behavior of the live K=7 DFlash2 arms (different method,
  different placement). Intended for a **dedicated capture placement**, never
  the traffic arm — running it on a live arm would force k=1 and break
  speculative decoding.
- This mod only **unblocks the method** so the capture placement can boot. The
  disk-offload + provenance layer (writing the cached hidden states to NAS) is a
  separate writer — see `scripts/training-capture/`.

## Files

- `patches/capture-allowlist.diff` — the one-line allowlist addition (package-relative a/ b/ paths).
- `patches/apply.sh` — verifies SHA256SUMS, applies idempotently via `patch -p1` against the installed vllm package (qwen4 image ships no git).
- `run.sh` — entry point; delegates to `patches/apply.sh`.
- `SHA256SUMS` — pins repo bytes of the patch files.
- `replay.sha256` — pins the post-patch hash of `model_executor/models/config.py` for already-applied detection + final verification.

## Apply

Inside the capture container image build (same mechanism as qwen4-dflash2):

```bash
bash mods/qwen4-extract-hidden-states-capture/run.sh
```

Idempotent: an already-applied patch is detected against `replay.sha256` and skipped.