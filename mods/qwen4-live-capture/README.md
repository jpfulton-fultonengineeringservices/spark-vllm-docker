# qwen4-live-capture

Per-request live capture for the Qwen4 K=7 serving arm: captures, for **every
request served**, the request content (prompt tokens), the target aux hidden
states at the DFlash2 tap layers, and a provenance sidecar — written to a NAS
folder structure **during serving**, forming the speculator-training corpus.

## Why a live-arm writer (not the extract_hidden_states capture method)

The training corpus must reflect the **serving configuration's on-policy
states**. The live K=7 arm already computes exactly these aux hidden states —
the DFlash2 drafter consumes them every forward. This mod persists them per
request with correct attribution, with **zero change to serving behavior**
(K=7, sampling, context, prefix caching all untouched).

The `extract_hidden_states` method (the separate capture recipe) forces k=1 /
no-drafter and runs a different execution regime (plain-AR, not spec-decode
verification). It is a complementary offline-replay tool, NOT this path. Note:
`extract_hidden_states` forces only the *drafter slot* to greedy; the target
still samples per the request's temperature/top-p, so its states are also
on-policy in the sampling sense — the real distinction is execution regime, not
greedy-vs-sampled.

## What it captures (per request, on completion)

```
<nas-root>/live/<YYYYMMDD>/<req_id>/
  prompt-tokens.json          # the request's prompt token ids (input content)
  hidden-h<layer>.safetensors # one [num_tokens, 2048] BF16 tensor per tapped layer
  provenance.json             # model_id/recipe/image, layer ids, dtype, token
                              # counts, timestamps, sha256 per shard
```

Default tapped layers `(20, 24, 28, 32, 36)` — the DFlash2 `target_layer_ids
[19,23,27,31,35]` + 1 (dflash ids are capture-after output-of-L; the Qwen4 aux
tap is input-of-L). Override with `QWEN4_CAPTURE_LAYER_IDS`.

## Attribution (the load-bearing piece)

The engine runs interleaved batched forwards: one forward's tokens belong to
many requests. The hook reconstructs per-request token ranges from the
scheduler's own bookkeeping:

- `SchedulerOutput.num_scheduled_tokens` (req_id → token count) per step;
- the batch token axis is laid out by `sort_batch_req_ids` over that dict
  (decode/verify → short_extend → prefill, ascending count), so the step's
  tokens are contiguous per-request runs in sorted order;
- the hook mirrors that sort, cumsums the counts, and slices each request's
  range;
- prompt tokens are stashed at `add_requests` (`NewRequestData.prefill_token_ids`);
- completion is `SchedulerOutput.finished_req_ids`, which flushes the record.

**Integrity guard:** if the scheduled-token sum ≠ the aux hidden-state token
axis (DP/cudagraph padding), the step is **skipped and counted**
(`writer.axis_mismatch`), never mis-sliced into the dataset. Unexpected hook
exceptions are counted (`writer.hook_errors`) and logged. Both counters are
surfaced at `close()`, so silent corruption is impossible.

## Async / direct-to-NAS

node1's "local" disk IS `/cluster-shared` (the same NVMe, ~89% full); there is
no separate fast local volume to spool to, and full capture is ~1.2 GB of hidden
states per full-length request (~60K-token prompts × 5 taps × 2048 × 2 B). So
the writer runs in a **daemon thread writing directly to the NAS** (NFS4, 60 TB),
detached from the engine step. A bounded queue (default 64) with drop-with-
counter backpressure keeps a slow NAS from wedging the engine — capture must
never break serving.

## Env gate

Inert unless `QWEN4_CAPTURE_DIR` is set. The recipe supplies it plus
`QWEN4_CAPTURE_WRITER` (path to the bundled `live_capture_writer.py` inside the
container). `QWEN4_CAPTURE_RECIPE` / `QWEN4_CAPTURE_IMAGE_ID` feed provenance.

## NAS mount requirement

`/nas-1` is NOT mounted into the serving container by default. The capture
recipe must mount it via `VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /nas-1:/nas-1"`
(launch-cluster.sh appends this to docker args on every rank). Verify `/nas-1`
is mounted on every rank node before launching (it is on the GX10 fleet).

## Files

- `patches/live-capture.diff` — the model_runner hook (4 hunks: writer init,
  prompt stash, per-step attribution + integrity guard, completion flush).
- `patches/apply.sh` — idempotent apply (SHA256SUMS verify → dry-run → apply →
  replay-hash verify).
- `patches/SHA256SUMS` / `replay.sha256` — byte pins.
- `run.sh` — entry point.
- The writer module is bundled INSIDE this mod dir
  (`mods/qwen4-live-capture/live_capture_writer.py`) so it travels with the
  `docker cp` of the mod dir -- launch-cluster.sh copies only the mod dir, not
  `scripts/`. The recipe points `QWEN4_CAPTURE_WRITER` at its container path
  `/workspace/mods/qwen4-live-capture/live_capture_writer.py`.

## Apply

```bash
bash mods/qwen4-live-capture/run.sh
```

Idempotent: an already-applied patch is detected against `replay.sha256` and skipped.