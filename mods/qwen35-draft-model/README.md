# Qwen3.5 standalone draft-model method guard

Runtime-only opt-in mod that stops vLLM from rewriting a standalone
`qwen3_5` drafter config into an MTP head, so an explicit
`method="draft_model"` survives method detection and loads the checkpoint as
published.

## Problem

`SpeculativeConfig.get_draft_hf_overrides` routes `method="draft_model"` with
dictionary target overrides through `_apply_mtp_dict_hf_override`, whose first
statement is `hf_config_override()`. That normalizer rewrites every
`qwen3_5` / `qwen3_5_text` / `qwen3_5_moe*` config into an MTP head:
`model_type = "qwen3_5_mtp"`, `architectures = ["Qwen3_5MTP"]` (or
`Qwen3_5MoeMTP`), and `n_predict` taken from `mtp_num_hidden_layers`.

Method detection then sees an MTP model type and sets `method = "mtp"`, so the
unreachable `elif self.method == "draft_model"` arm never runs and vLLM
instantiates `Qwen3_5MTP` — a draft head that reads the target's embedding and
output head — against a complete drafter checkpoint such as
`nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`, which ships its own tied 2560-wide
embedding and LM head over the target's 248,320-token vocabulary. The model
card states the distinction directly: the checkpoint is "a complete language
model rather than a draft head, sharing the target's tokenizer and
vocabulary", while "the MTP head carries no embedding or output head of its
own and reads the target's, which are a further 2.54B parameters it does not
have to store but cannot run without". The two shapes are incompatible by
construction, not by configuration, so the mismatch cannot be resolved with an
override.

The `require_mtp` guard on that arm does not help. It is evaluated *after*
`hf_config_override()` has already rewritten the config, so the guard always
passes for a `qwen3_5` draft, and the `architectures` / `model_type` patches
are dropped by the loop that follows.

## What it changes

For `method="draft_model"` only, the draft override is bound to a new picklable
static method, `_apply_draft_model_hf_override`, which applies the target's
dict patches the same way — ignoring `architectures` and `model_type`, merging
nested dicts and nested config objects — but does **not** call
`hf_config_override()`. The drafter keeps its own `model_type`, so detection
keeps `draft_model`.

That is sufficient because `draft_model` is implemented only by the V1 model
runner: `vllm/v1/spec_decode/draft_model.py::DraftModelProposer` is constructed
with `pass_hidden_states_to_model=False`, sizes itself from
`draft_model_config.get_hidden_size()`, and overrides
`_maybe_share_embeddings` / `_maybe_share_lm_head` to share nothing. No
speculator code is patched; only method selection is.

Note that vLLM returns `VLLM_USE_V2_MODEL_RUNNER` before it consults the list
of unsupported V2 features, so an explicit pin is honoured rather than
downgraded: callers must set `VLLM_USE_V2_MODEL_RUNNER=0` instead of relying on
a graceful fallback. Operators must therefore set it to `0` explicitly. The four
Qwen-drafter arms of `qwen3.8-27b-nvfp4` (`*-draft4b`, `*-draft08b`) do exactly
that: each pins `"0"`, lists this mod, and exports `QWEN35_DRAFT_MODEL: "1"`, so
they no longer fail closed on `Model Runner V2 does not yet support:
speculative method 'draft_model'`. Drop either half of that pair - the pin or
the gated mod - and the arm fails closed again with exactly that message, which
is why the three settings are documented together here. The two `*-draftllama`
arms pin `"0"` but deliberately omit this mod, because a `llama` /
`LlamaForCausalLM` draft config is never rewritten into an MTP head; the plain
and `*-mtp` arms stay on `"1"`.

The checkpoint's own contract is preserved. The card says the draft "samples a
block of candidate tokens autoregressively under the target's serving policy
(temperature 1.0, top-k 20, top-p 0.95), and the target verifies the block by
rejection sampling against the same policy, resampling a rejected token from
the residual distribution". That probabilistic drafting is what the recipes'
`draft_sample_method: "probabilistic"` requests; the mod neither forces greedy
drafting nor rewrites the drafter's config. The card also states that "the
published checkpoints are standard HuggingFace models and also load in vLLM,
SGLang and TRT-LLM", so the defect is vLLM's method selection, not the
checkpoint.

## Usage

`run.sh` requires `QWEN35_DRAFT_MODEL=1` in its environment, or that string in
`/workspace/exec-script.sh`. It is inert otherwise. Mods run before native
`launch-cluster.sh` copies the exec script, so initial native launches must
pass the flag as a container environment argument. CCI passes recipe
environment as container `-e` arguments before mod application.

```bash
./launch-cluster.sh \
  --apply-mod mods/qwen35-draft-model \
  -e QWEN35_DRAFT_MODEL=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=0 \
  exec \
  vllm serve /model \
    --speculative-config '{"method":"draft_model","model":"/drafter","num_speculative_tokens":16,"draft_sample_method":"probabilistic"}' \
    ...
```

The runner performs exact anchor replacements, fails closed on incompatible or
partially patched source, compiles the result before writing, and is
idempotent.

## Verification

Red/green performed inside image content ID
`sha256:c34501ebfa793ce49408a72e559e70b765fd1e28e1f6012370a744635340cc02`
(vLLM `0.1.dev21830+g8244d1c44`), configuration only:

- before the mod, `get_draft_hf_overrides("draft_model", {})` applied to a
  `qwen3_5_text` / `["Qwen3_5ForCausalLM"]` draft yields
  `("qwen3_5_mtp", ["Qwen3_5MTP"], 1)`;
- after the mod it yields `("qwen3_5_text", ["Qwen3_5ForCausalLM"], absent)`;
- `method="mtp"` still yields `qwen3_5_mtp` / `Qwen3_5MTP`;
- the returned `functools.partial` survives a pickle round-trip — required
  because the draft `ModelConfig` is sent to spawned engine-core processes —
  and still applies its dict patches;
- a second application reports already-applied with exit code 0.

These are configuration-only observations. They do not establish GPU loading,
generation, acceptance rate, or Mooncake transfer. The acceptance figures in
circulation for this checkpoint (5.58 on the SPEED-Bench qualitative subset and
5.11 on the throughput-32k subset at draft block size 16, against 3.81 and 3.86
for the target's built-in MTP head; trained at 12,288 sequence length with
nvidia-modelopt v0.48.0rc0) are the model card's numbers, not measurements
taken here.

## Scope and limitations

This changes method selection only. It is inert for every other draft method
(eagle, eagle3, mtp, dflash, dspark, medusa), which keep the original MTP
normalization path. It does not give the V2 model runner `draft_model`
support, so the `VLLM_USE_V2_MODEL_RUNNER=0` pin is still required.

### Required, but not sufficient, for a hybrid drafter

`draft_model` runs only on the V1 model runner, and that runner's proposer is
attention-only, so a hybrid drafter is silently degraded. Verified in image
content ID `sha256:c34501ebfa793ce49408a72e559e70b765fd1e28e1f6012370a744635340cc02`
(vLLM `0.1.dev21830+g8244d1c44`):

- `vllm/v1/spec_decode/llm_base_proposer.py` discovers draft layers with
  `get_layers_from_vllm_config(vllm_config, AttentionLayerBase)` and keeps only
  those whose `get_kv_cache_spec()` is not `None` (its
  `_draft_attn_layer_names`). `GatedDeltaNetAttention` is declared as
  `class GatedDeltaNetAttention(PluggableLayer, MambaBase)`
  (`model_executor/layers/mamba/gdn/base.py:22`), so it is not an
  `AttentionLayerBase` and never enters `_draft_attn_layer_names`. A
  `grep -n "mamba|Mamba|hybrid"` over `v1/spec_decode/llm_base_proposer.py`
  returns nothing.
- Both drafting forwards wrap the drafter in
  `set_forward_context(per_layer_attn_metadata, ...)`, where
  `per_layer_attn_metadata` is built solely over `self.draft_attn_groups`. The
  draft's GDN prefixes are therefore absent from the forward context.
- `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:2040-2051`
  does `attn_metadata = forward_context.attn_metadata.get(self.prefix)`; when
  that is `None` it calls `self._warmup_prefill_kernels(...)` and returns
  without touching `core_attn_out`. On a Qwen3.5 drafter — 32 layers with
  `full_attention_interval: 4` in its published config, i.e. 24 Gated DeltaNet
  and 8 full-attention layers —
  that makes 24 of 32 layers no-ops on every drafting step: no state read, no
  state written, stale output buffer. There is no assert and no log; only a
  collapsed acceptance length shows it.
- The target side is unaffected. `GDNAttentionMetadata` carries
  `spec_sequence_masks` and the target's own GDN layers handle speculative
  blocks correctly, which is why the target's built-in MTP head works on this
  hybrid model. The gap is strictly draft-side.

So this mod is required for any `method="draft_model"` run against a Qwen3.5
drafter and it is not sufficient. Do not expect NVIDIA's published acceptance
(5.58 / 5.11 at draft block size 16) from a hybrid drafter until upstream vLLM
gives the V1 proposer a mamba path — per-draft-step GDN metadata plus state
slot management compatible with `--mamba-cache-mode align`. The V1 runner also
has no request-boundary recurrent checkpoints.

What it still buys: `method="draft_model"` survives detection, so it is the
right thing for pure-attention drafters today, and it is what makes a hybrid
drafter boot at all — turning the degradation into an observable acceptance
collapse instead of a config-rewrite failure.

## Removal condition

Drop this mod once upstream vLLM either supports `draft_model` on the V2 model
runner or stops rewriting a standalone draft config into an MTP head when the
caller explicitly asked for `draft_model`.
