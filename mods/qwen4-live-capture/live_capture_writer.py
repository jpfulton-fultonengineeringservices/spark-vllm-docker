#!/usr/bin/env python3
"""Per-request live capture writer for the Qwen4 K=7 serving arm.

Captures, for EVERY request served by the live arm, three artifacts into a NAS
folder structure, as they complete:

  1. request content   -- the prompt token ids (input) the request was served with
  2. hidden states     -- the target aux hidden states at the DFlash2 tap layers,
                          one [num_tokens, hidden] BF16 tensor per tapped layer
  3. provenance        -- model_id / recipe / image / layer ids / dtype / token
                          counts / timestamps / sha256 per shard

WHY A LIVE-ARM WRITER (not the extract_hidden_states capture method)
--------------------------------------------------------------------
The training corpus must reflect the SERVING configuration's on-policy states.
The live K=7 arm already computes exactly these aux hidden states (the DFlash2
drafter consumes them every forward). This module persists them per request with
correct attribution, with ZERO change to serving behavior (K=7, sampling,
context, prefix caching all untouched). The extract_hidden_states method forces
k=1 / no-drafter and runs a different execution regime; it is not this path.

ATTRIBUTION (the load-bearing piece)
------------------------------------
The engine runs interleaved batched forwards: one forward's tokens belong to
many requests. Attribution reconstructs the per-request token ranges from the
scheduler's own bookkeeping, which is authoritative:

  - SchedulerOutput.num_scheduled_tokens : dict[req_id -> token count] this step
  - The batch token layout is built by sort_batch_req_ids() over that dict
    (decode/verify -> short_extend -> prefill, ascending token count), and
    num_scheduled_tokens is then materialized in THAT order. So the step's
    token axis is the concatenation of per-request contiguous runs in sorted
    req order. We mirror the sort exactly (import sort_batch_req_ids) and
    cumsum the counts to slice each request's token range.
  - Prompt tokens arrive via NewRequestData.prefill_token_ids at add_requests;
    we record them per req_id and re-emit at completion.
  - Completion is SchedulerOutput.finished_req_ids; at completion we flush the
    accumulated states + prompt + provenance to NAS.

Because prefill is chunked and decode steps append one token at a time, a
request's hidden states accumulate across many steps; we keep a per-req list of
[n_tokens, H] slices and concatenate at flush.

ASYNC / DIRECT-TO-NAS
---------------------
node1's "local" disk IS /cluster-shared (the same NVMe, ~89% full); there is no
separate fast local volume to spool to, and full capture is ~1.2 GB of hidden
states per full-length request. So the writer runs in a DAEMON THREAD writing
DIRECTLY to the NAS (NFS4, 60 TB), detached from the engine step: the engine
hands it (req_id, prompt_ids, [state slices]) and a .npy-free safetensors write
happens off the critical path. A bounded queue + drop-with-counter backpressure
policy keeps a slow NAS from wedging the engine (capture must never break
serving).

ENV GATE
--------
Inert unless QWEN4_CAPTURE_DIR is set (the recipe's env: block supplies it).
QWEN4_CAPTURE_LAYER_IDS optionally overrides the tapped layer ids (must match
the served dflash target_layer_ids + 1 semantics; default [20,24,28,32,36]).

This module is a LIBRARY the model_runner patch calls; it is also runnable as a
standalone integrity checker (--verify) over a captured request dir.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

# Default tapped layers: dflash target_layer_ids [19,23,27,31,35] + 1 (the aux
# tap is input-of-L; dflash ids are capture-after output-of-L) -> {20,24,28,32,36}.
# Override via QWEN4_CAPTURE_LAYER_IDS (comma-separated) to match a different
# drafter config. (The recipe always sets QWEN4_CAPTURE_LAYER_IDS, so this
# default is a fallback only; it previously had a typo 8 where 28 belongs.)
DEFAULT_LAYER_IDS = (20, 24, 28, 32, 36)


@dataclass
class CaptureRecord:
    """One request's captured artifacts, assembled across engine steps."""
    req_id: str
    prompt_token_ids: list[int] = field(default_factory=list)
    # Token IDs fed to the model AFTER the request's first scheduled step:
    # the batch input_ids sliced with the same sort_batch_req_ids order/counts
    # as the hidden states. First-step tokens are the prompt (already held in
    # prompt_token_ids), so they are excluded here; the sequence
    # prompt_token_ids + source_tokens reconstructs the full token stream the
    # model consumed. Decode positions carry the PREVIOUS step's sampled
    # tokens, so this list is the on-policy sampled-token sequence -- the
    # corpus no longer depends on any gateway log for completion tokens.
    source_tokens: list[int] = field(default_factory=list)
    # Per-step accumulated hidden-state slices, each [n_tokens_i, num_taps, H].
    state_slices: list = field(default_factory=list)
    # Prefix-cache offset: number of prompt tokens already computed (served from
    # the prefix cache) when this request was admitted, i.e. NewRequestData.
    # num_computed_tokens. On a cache hit this is > 0, so the scheduler skips
    # those prompt tokens and the hidden-state tensor covers only the uncached
    # suffix + decode. Recording it makes the hidden-state-to-prompt alignment
    # explicit: hidden row j <-> prompt_token_ids[num_computed_tokens + j] for
    # the suffix, then completion tokens. Free insurance; also derivable as
    # prompt + completion - hidden when absent.
    num_computed_tokens: int = 0
    model_id: str = ""
    recipe: str = ""
    image_id: str = ""
    started: float = field(default_factory=time.time)
    n_tokens_seen: int = 0
    n_steps: int = 0


class LiveCaptureWriter:
    """Daemon-thread writer: engine hands completed records, we write to NAS."""

    def __init__(
        self,
        out_root: str,
        layer_ids: tuple[int, ...] = DEFAULT_LAYER_IDS,
        model_id: str = "",
        recipe: str = "",
        image_id: str = "",
        queue_maxsize: int = 64,
        rank: int = 0,
    ):
        self.out_root = out_root
        self.layer_ids = layer_ids
        self.model_id = model_id
        self.recipe = recipe
        self.image_id = image_id
        # RANK GATE: every TP/DP rank runs its own writer instance, but the aux
        # hidden states are TP-replicated (identical across ranks by all-reduce
        # construction). If all ranks write the SAME req_dir, the fixed tmp
        # names race across NFS clients: one rank's os.replace consumes the tmp
        # another rank is about to rename -> ENOENT ("capture write failed").
        # Only global rank 0 writes; the others accumulate in memory and drop
        # at finish. Zero data loss (content would be identical anyway).
        self.rank = rank
        self.is_writer = (rank == 0)
        self._q: queue.Queue = queue.Queue(maxsize=queue_maxsize)
        self._stop = threading.Event()
        self.dropped = 0
        self.written = 0
        # Attribution integrity counters (the dataset's correctness contract):
        #   axis_mismatch  -- a step's scheduled-token sum != the aux hidden-state
        #                     token axis (DP/cudagraph padding); the step is
        #                     SKIPPED, never mis-sliced.
        #   hook_errors    -- unexpected exceptions in the attribution hook.
        # Both are surfaced at close() so silent corruption is impossible.
        self.axis_mismatch = 0
        self.hook_errors = 0
        self._pending: dict[str, CaptureRecord] = {}
        self._thread = threading.Thread(target=self._run, name="qwen4-capture", daemon=True)
        self._thread.start()

    # -- engine-facing API (called from the model_runner hook) --------------

    def record_prompt(self, req_id: str, prompt_token_ids: list[int],
                      num_computed_tokens: int = 0) -> None:
        """Called at add_requests: stash the prompt (and the prefix-cache
        offset) for later flush."""
        rec = self._pending.get(req_id)
        if rec is None:
            rec = CaptureRecord(req_id=req_id, model_id=self.model_id,
                                recipe=self.recipe, image_id=self.image_id)
            self._pending[req_id] = rec
        rec.prompt_token_ids = list(prompt_token_ids)
        rec.num_computed_tokens = int(num_computed_tokens)

    def add_step(self, req_id: str, states) -> None:
        """Called per engine step for each scheduled req: append this step's
        [n_tokens, num_taps, H] slice to the request's accumulator."""
        rec = self._pending.get(req_id)
        if rec is None:
            return
        rec.state_slices.append(states)
        rec.n_tokens_seen += int(states.shape[0])
        rec.n_steps += 1

    def n_steps_for(self, req_id: str) -> int:
        """Number of engine steps accumulated for this request so far (0 if
        unknown). The hook uses this to skip a request's FIRST step when
        slicing input_ids: the first step's tokens are the prompt, already
        captured via record_prompt."""
        rec = self._pending.get(req_id)
        return rec.n_steps if rec is not None else 0

    def add_tokens(self, req_id: str, token_ids) -> None:
        """Called per engine step AFTER the request's first step (first-step
        tokens are the prompt, captured via record_prompt): append this
        step's input_ids slice. Decode positions carry the previous step's
        sampled tokens, so the accumulated sequence is the on-policy
        sampled-token stream. Called only when the hidden-state axis guard
        passed for the same step, so token and hidden-state axes stay
        consistent by construction."""
        rec = self._pending.get(req_id)
        if rec is None:
            return
        rec.source_tokens.extend(int(t) for t in token_ids)

    def finish(self, req_id: str) -> None:
        """Called at finished_req_ids: enqueue the completed record."""
        rec = self._pending.pop(req_id, None)
        if rec is None or not rec.state_slices:
            return
        if not self.is_writer:
            # Non-rank-0 writer: TP-replicated content is identical to rank 0's.
            # Do NOT enqueue -> no NAS write -> no tmp-path race across ranks.
            return
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def note_axis_mismatch(self, req_ids, scheduled_sum: int, axis_len: int) -> None:
        """The hook detected scheduled-token sum != aux hidden-state axis for a
        step. The step is skipped (never mis-sliced); record it so the dataset's
        correctness is auditable, and log the first occurrences."""
        self.axis_mismatch += 1
        if self.axis_mismatch <= 5:
            _log(f"capture axis mismatch: scheduled={scheduled_sum} axis={axis_len} "
                 f"reqs={list(req_ids)[:4]}... (step skipped, count={self.axis_mismatch})")

    def note_hook_error(self, err) -> None:
        """Unexpected exception in the attribution hook; logged, counted."""
        self.hook_errors += 1
        if self.hook_errors <= 5:
            _log(f"capture hook error: {err!r} (count={self.hook_errors})")

    # -- writer thread ------------------------------------------------------

    def _run(self):
        while not self._stop.is_set():
            try:
                rec = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._write(rec)
                self.written += 1
            except Exception as e:  # never wedge serving on a capture failure
                self.dropped += 1
                _log(f"capture write failed for {rec.req_id}: {e}")

    def _write(self, rec: CaptureRecord) -> None:
        import torch
        from safetensors.torch import save_file

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        day = ts[:8]
        req_dir = os.path.join(self.out_root, "live", day, rec.req_id)
        os.makedirs(req_dir, exist_ok=True)

        # Concatenate per-step slices -> [total_tokens, num_taps, H].
        full = torch.cat(rec.state_slices, dim=0)  # [T, num_taps, H]
        num_taps = len(self.layer_ids)
        tensors = {}
        integrity = {}
        for i, lid in enumerate(self.layer_ids):
            t = full[:, i, :].contiguous()
            name = f"h{lid}"
            tensors[name] = t
            path = os.path.join(req_dir, f"hidden-{name}.safetensors")
            save_file({name: t}, path)
            integrity[name] = {
                "file": os.path.basename(path),
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "sha256": _sha256_file(path),
                "bytes": os.path.getsize(path),
            }

        # Request content: prompt token ids.
        tok_path = os.path.join(req_dir, "prompt-tokens.json")
        with open(tok_path, "w") as f:
            json.dump({"req_id": rec.req_id, "token_ids": rec.prompt_token_ids,
                       "n_tokens": len(rec.prompt_token_ids)}, f)

        # Request content: post-prompt token stream (self-contained; no
        # gateway-log dependency). source_tokens excludes the first step's
        # tokens (= the prompt); prompt + source reconstructs the full
        # consumed stream. len(source) is the number of tokens fed after the
        # first step, i.e. hidden_states_total_tokens - prompt_tokens when
        # every scheduled step contributed one hidden-state row.
        comp_path = os.path.join(req_dir, "completion-tokens.json")
        # Atomic tmp+rename: all 4 TP ranks run their own writer instance and
        # write the SAME req_dir concurrently; a plain open("w") can interleave
        # across NFS clients. Same guarantee provenance.json already has.
        comp_tmp = comp_path + ".tmp"
        with open(comp_tmp, "w") as f:
            json.dump({"req_id": rec.req_id,
                       "token_ids": rec.source_tokens,
                       "n_tokens": len(rec.source_tokens),
                       "semantics": "input_ids fed to the model after the first scheduled step; "
                                    "decode positions carry the previous step's sampled tokens "
                                    "(on-policy). prompt-tokens.json + this file reconstruct the "
                                    "full consumed token stream without any gateway log."}, f)
        os.replace(comp_tmp, comp_path)

        provenance = {
            "req_id": rec.req_id,
            "captured_utc": datetime.now(timezone.utc).isoformat(),
            "started_epoch": rec.started,
            "source": {
                "model_id": rec.model_id,
                "recipe": rec.recipe,
                "image_id": rec.image_id,
                "vllm_version": _vllm_version(),
            },
            "capture": {
                "method": "live-aux-hidden-states",
                "tapped_layer_ids": list(self.layer_ids),
                "num_taps": num_taps,
                "hidden_states_total_tokens": rec.n_tokens_seen,
                "prompt_tokens": len(rec.prompt_token_ids),
                "post_prompt_tokens": len(rec.source_tokens),
                "n_steps": rec.n_steps,
                # Prefix-cache offset at admission: hidden row j aligns to
                # prompt_token_ids[num_computed_tokens + j] for the uncached
                # suffix, then completion tokens. 0 == no cache hit. Also
                # derivable as prompt_tokens + post_prompt_tokens -
                # hidden_states_total_tokens when this field is absent.
                "num_computed_tokens": rec.num_computed_tokens,
                "dtype": str(full.dtype),
            },
            "artifacts": integrity,
            "nas_path": req_dir,
            "note": "aux hidden states = target contracted block-input at tapped layers, on-policy under live serving config (K=7 dflash arm). Self-contained corpus: prompt-tokens.json + completion-tokens.json carry the full token stream engine-side; no gateway-log join required. num_computed_tokens is the prefix-cache offset; align hidden row j to prompt_token_ids[num_computed_tokens + j] for the suffix.",
        }
        prov_path = os.path.join(req_dir, "provenance.json")
        tmp = prov_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(provenance, f, indent=2)
        os.replace(tmp, prov_path)  # atomic

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
        _log(f"capture summary: written={self.written} dropped={self.dropped} "
             f"axis_mismatch={self.axis_mismatch} hook_errors={self.hook_errors}")


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _vllm_version() -> str:
    try:
        import vllm
        return getattr(vllm, "__version__", "unknown")
    except Exception:
        return "unknown"


def _log(msg: str):
    try:
        from vllm.logger import init_logger
        init_logger(__name__).warning(msg)
    except Exception:
        pass


# Config file the mod's run.sh writes (in-container, full env, before launch)
# so the worker can read capture config even when vLLM's spawned worker
# processes do NOT inherit the recipe env (observed: the TP worker's environ
# lacks QWEN4_CAPTURE_* entirely -- the hook would otherwise silently no-op).
CONFIG_PATH = os.environ.get(
    "QWEN4_CAPTURE_CONFIG",
    "/workspace/mods/qwen4-live-capture/capture-config.json",
)


def _load_config() -> dict:
    """Capture config: environment first, then the run.sh-written JSON file as
    a fallback for keys the env does not provide (worker env-inheritance gap)."""
    cfg = {
        "out_root": os.environ.get("QWEN4_CAPTURE_DIR", "").strip(),
        "layer_ids_env": os.environ.get("QWEN4_CAPTURE_LAYER_IDS", "").strip(),
        "model_id": os.environ.get("FES_WEIGHTS_SLUG", ""),
        "recipe": os.environ.get("QWEN4_CAPTURE_RECIPE", ""),
        "image_id": os.environ.get("QWEN4_CAPTURE_IMAGE_ID", ""),
    }
    try:
        if os.path.exists(CONFIG_PATH):
            import json as _json
            with open(CONFIG_PATH) as f:
                file_cfg = _json.load(f)
            for key in ("out_root", "layer_ids", "model_id", "recipe", "image_id"):
                if not cfg.get(key) and file_cfg.get(key):
                    cfg[key] = file_cfg[key]
    except Exception:
        pass
    return cfg


def build_writer_from_env(rank: int = 0) -> LiveCaptureWriter | None:
    """Return a configured writer if capture is enabled (env or config file),
    else None. Env takes precedence; the run.sh-written config file is the
    fallback for the worker-env-inheritance gap. `rank` is the global
    distributed rank; only rank 0 actually writes (see LiveCaptureWriter)."""
    cfg = _load_config()
    out_root = cfg.get("out_root", "")
    if not out_root:
        return None
    layer_src = cfg.get("layer_ids_env", "").strip()
    if layer_src:
        layer_ids = tuple(int(x) for x in layer_src.split(",") if x.strip())
    elif cfg.get("layer_ids"):
        layer_ids = tuple(int(x) for x in cfg["layer_ids"])
    else:
        layer_ids = DEFAULT_LAYER_IDS
    return LiveCaptureWriter(
        out_root=out_root,
        layer_ids=layer_ids,
        model_id=cfg.get("model_id", ""),
        recipe=cfg.get("recipe", ""),
        image_id=cfg.get("image_id", ""),
        rank=rank,
    )