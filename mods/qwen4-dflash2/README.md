# mods/qwen4-dflash2

Launch-time patch mod for `vllm-node-b12x-qwen4`: teach that image's vLLM
(`0.1.dev26393+gf247de72b`, from `vllm/vllm-openai:qwen4`) to serve RadixArk
DFlash2 drafters against the Qwen4 target, so
`qwen4-35b-a3b-nvfp4-{2x,4x}-dflash2{,-k7}-fulton` can run.

Three patches, applied by `patches/apply.sh` (run via `run.sh` on every rank
at launch):

- `allowlist.diff` — `model_executor/models/config.py`: admit `"dflash"` in
  the Qwen4Exp speculative-method allowlist. `Qwen4MoeForConditionalGeneration`
  aliases onto the same `Qwen4ExpForConditionalGenerationConfig`, so this is
  the only allowlist site. Stock vLLM rejects dflash for Qwen4 here
  (`mtp`/`ngram`/`ngram_gpu` only).
- `block-input-tap.diff` — `models/qwen4_exp/nvidia/model.py`: `Qwen4ExpModel`
  becomes an `EagleModelMixin`; each decoder layer receives an optional
  `aux_hidden_states` list and, at `layer_idx in self.aux_hidden_state_layers`,
  appends the HC-mixed `block_input` (the state after the attention
  hyper-connection mix, after `sp_all_gather`) — NOT the HC stream mean, which
  loses ~30% acceptance. `get_model`/`forward` returns
  `(sample_hidden_states, aux_hidden_states)` when aux layers are set, and
  `_set_aux_hidden_state_layers` bounds-checks to `[0, num_hidden_layers]`.
  With no aux layers configured (the native-MTP arms) the file behaves exactly
  as before.
- `ring-cap.diff` — `models/qwen4_exp/common/qsa_indexer.py`: replace the QSA
  ring-capacity assert with sethforprivacy's while-rounding (grow `capacity`
  in `compress_ratio` increments until it divides the engine-chosen block
  size). No-op at K=3 (capacity 8 divides the block); the enabler at K=7
  (capacity 12 vs block 2240 aborts the boot otherwise).

## Provenance

- `block-input-tap.diff` adapts
  `https://github.com/JDLondon7/qwen4-dflash-spark` `patches/0001-qwen4exp-dflash-block-input.patch`
  (MIT; upstream vLLM is Apache-2.0), measured on this exact target+drafter
  pair: 87-92 tok/s greedy (~2.2-2.4x no-spec), acceptance 3.06 greedy /
  2.13 sampled, K=3, FP8 KV. Re-derived for this image's tree (class at
  line 493 vs the reference's 491; anchors otherwise identical).
- `ring-cap.diff` ports the fix sethforprivacy reported in
  vllm-project/vllm#72364 (`AssertionError: QSA ring capacity 12 must divide
  the attention block size 2240` at K=7 with FP8 KV).
- Upstream trackers: vllm-project/vllm#56088 (issue), #66787 (aux tap PR),
  #72364 (dflash allowlist + ring fix PR), #73293. All OPEN as of 2026-12-13.

## Removal condition

Delete this mod when the qwen4 image's vLLM lands the dflash allowlist + aux
tap + ring fix upstream; the recipes then drop the `mods/qwen4-dflash2` entry
only (nothing else references it).

## Hash pinning

The diffs and `replay.sha256` match `vllm-node-b12x-qwen4`'s vLLM tree only.
`apply.sh` verifies `SHA256SUMS` before applying and `replay.sha256` (the
post-patch state of the three files) after; it fails loudly on any other
build. The image ships no git, so the driver uses `patch(1)` with `-p1` from
the vllm package directory (PR eugr#477's `git apply` path installs git via
apt at runtime; `docker/Dockerfile.qwen4` documents that this image's mods do
not carry git). An already-applied patch is detected by comparing the
installed file against its pinned post-patch hash and skipped, so re-launches
are safe and a launch interrupted between patches self-heals on the next run.