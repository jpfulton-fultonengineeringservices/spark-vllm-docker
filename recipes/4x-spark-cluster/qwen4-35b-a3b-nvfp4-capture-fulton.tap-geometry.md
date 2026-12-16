# Capture Tap-Point → Model Geometry Map

**Companion to:** `qwen4-35b-a3b-nvfp4-capture-fulton.yaml` (this directory)
**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`Qwen4MoeForConditionalGeneration`, aliased to `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration`)
**Purpose:** explain exactly what tensor each `eagle_aux_hidden_state_layer_ids` capture id reads, and how those ids map onto the checkpoint's layer geometry. Read this before changing the tap set or interpreting captured `hidden-h<N>.safetensors` files.

---

## 1. The capture id set

The recipe declares (both `defaults.EAGLE_AUX_LAYER_IDS` and `env.QWEN4_CAPTURE_LAYER_IDS`, kept in sync):

```
[4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
```

This is the **OUTPUT framing** of the 10 full-attention layers: each id `N` captures the contracted block-**input** of decoder layer `N`, which equals the **output** of layer `N−1`. Id `40` (== `num_hidden_layers`) is the special final-contraction tensor `sample_hidden_states`.

The writer emits one safetensors per id — `hidden-h4.safetensors`, `hidden-h8.safetensors`, … `hidden-h40.safetensors` — each `[tokens, 2048]` bf16.

---

## 2. The mapping table (id → geometry)

| Capture id (`eagle_aux`) | Tensor it reads | = output of full-attn layer | Position | Served DFlash2 tap? |
|---|---|---|---|---|
| **4** | contracted block-input of L4 | **L3** | early | no |
| **8** | contracted block-input of L8 | **L7** | early | no |
| **12** | contracted block-input of L12 | **L11** | mid | no |
| **16** | contracted block-input of L16 | **L15** | mid | no |
| **20** | contracted block-input of L20 | **L19** | late | **yes** (dflash id 19) |
| **24** | contracted block-input of L24 | **L23** | late | **yes** (dflash id 23) |
| **28** | contracted block-input of L28 | **L27** | late | **yes** (dflash id 27) |
| **32** | contracted block-input of L32 | **L31** | late | **yes** (dflash id 31) |
| **36** | contracted block-input of L36 | **L35** | late | **yes** (dflash id 35) |
| **40** | `sample_hidden_states` (final contraction) | — (no layer consumes it) | final | no (distillation target) |

The five **served DFlash2 taps** (`{20,24,28,32,36}`) are a strict **subset** of this capture set. The capture arm adds four earlier/mid full-attn outputs (`{4,8,12,16}`) and the final contraction (`40`) so a pre-training analysis phase can select the informative subset at train time rather than recapturing.

---

## 3. The +1 semantics convention (the trap)

Two naming conventions coexist and they differ by one. Getting this wrong silently captures the wrong tensors.

- **vLLM capture side — `eagle_aux_hidden_state_layer_ids`:** id `N` is **input-of-L** — it reads the contracted block-**input** of decoder layer `N`. Implemented in `mods/qwen4-dflash2/patches/block-input-tap.diff` (`_set_aux_hidden_state_layers`: *"Aux layer L is the contracted input of decoder layer L; L equal to num_hidden_layers is the final contraction"*). The per-layer hook appends `block_input` only when `layer_idx in aux_hidden_state_layers`.
- **Trainer side — speculators `--target-layer-ids`:** documented as **capture-after / output-of-L**. BUT the numeric ids passed to the trainer are **numerically identical** to the capture ids — the trainer consumes payload **columns positionally** and never re-interprets the numbers. So capture id `N` and trainer id `N` refer to the same tensor; the "output-of-L" label describes the *semantics of the tensor*, not a numeric offset.

**The served DFlash2 config uses the output-of-L label:** its `target_layer_ids [19,23,27,31,35]` are dflash-internal ids resolved by `eagle3_utils.py` to eagle_aux ids `{20,24,28,32,36}` (each +1). That resolution is why the served taps appear as `{20,…,36}` on the capture side. **Do not apply a further +1** when translating between this recipe's ids and the trainer's `--target-layer-ids` — they are the same numbers.

> Boundary note: capture id **39** would be input-of-L39 = output of **linear-attn** layer 38 (full-attn is `{…,35,39}`, so 38 is linear). It does **not** coincide with this set. Id **40** (`sample_hidden_states`) is distinct from 39. This recipe uses `{4,…,40}`, not 39.

---

## 4. Model geometry that constrains the taps

From the checkpoint geometry map (KB record `70260067`) and corrected tap geometry (KB record `c0354a07`):

| Property | Value |
|---|---|
| Layers | 40 (all MoE; `dense_layers` empty) |
| hidden_size | 2048 |
| Attention | hybrid: 30 linear + **10 full** at layers `{3,7,11,15,19,23,27,31,35,39}` (interval 4) |
| GQA | 16 Q heads / 2 KV heads, head_dim 256 |
| MoE | 256 experts, top-8 + shared expert |
| vocab | 248320 |
| max_position_embeddings | 1048576 |
| Per-layer hyper-connection | `block_inject_weight [4, 8192]` (4-stream); tap tensor is the post-HC-contraction, post-`sp_all_gather` block-input |

The 10 full-attention layers are exactly the tap candidates because full-attention layers carry the dense contextual mixing the drafter's next-token prediction relies on; the 30 linear-attention layers are cheaper/less informative per position. The capture set taps the **output of every full-attn layer** (10 taps) plus the final contraction.

---

## 5. Per-tap tensor shape and disk cost

- Each tap tensor: `[tokens, 2048]` bf16 = **4096 bytes per token-row per tap**.
- Stacked per step: `torch.stack(aux_hidden_states, dim=1)` → `[T, num_taps, 2048]`; the writer slices `full[:, i, :]` per id.
- 10 taps × 4096 B/row × 100M-row target = **~4.1 TB** on `/nas-1` (60 TB) — operator-approved.
- Per-row cost scales linearly with tap count: 1 tap = 4 KB/row, 5 taps = 20 KB/row, 10 taps = 40 KB/row.

---

## 6. Relationship to the served DFlash2 drafter

The served DFlash2 drafter (`/nas-1/models/qwen4/qwen4-35b-a3b-nvfp4-dflash2`) consumes 5 taps:

- dflash `target_layer_ids [19,23,27,31,35]` (output-of-L label)
- → eagle_aux ids `{20,24,28,32,36}` (what this capture set contains)
- drafter `block_size 8`, `selector_rank 256`, `selector_top_k 16`, `draft_vocab_size 248320` (full verifier vocab — a training constraint).

**Constraint for finetuning:** the DFlash2 context-KV channel builds its `fc` from the tap count (`fc = Linear(num_taps × 2048, 2048)`). The served `fc [2048,10240]` is 5-tap. A finetune that keeps the served fc weights must select **exactly 5 taps** (same-count retarget, config-only); any other count (including this 10-tap superset) is a **fresh-weights pretrain**. The pre-training analysis phase (`reports/qwen4-drafter-tap-evaluation.md` §4) selects the subset; if it lands on 5, served fc is reusable.

---

## 7. Where the implementation lives

| Concern | Location |
|---|---|
| Aux-tap append (input-of-L semantics) | `mods/qwen4-dflash2/patches/block-input-tap.diff` (`_set_aux_hidden_state_layers`, per-layer `block_input` append) |
| Model class + aux mixin | `vllm/models/qwen4_exp/nvidia/model.py` (`Qwen4ExpModel(nn.Module, EagleModelMixin)`; `_set_aux_hidden_state_layers` override with `[0, num_layers]` bounds; final-layer `sample_hidden_states` append) |
| Registry alias | `vllm/model_executor/models/registry.py` (`Qwen4MoeForConditionalGeneration` → `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration`) |
| Capture hook (stacks `[T, taps, H]`) | `mods/qwen4-live-capture/patches/live-capture.diff` (applied to `v1/worker/gpu/model_runner.py`) |
| Writer (one safetensors per id) | `mods/qwen4-live-capture/live_capture_writer.py` (`_write` loops `enumerate(layer_ids)`) |
| Recipe tap declaration | `recipes/4x-spark-cluster/qwen4-35b-a3b-nvfp4-capture-fulton.yaml` (`defaults.EAGLE_AUX_LAYER_IDS`, `env.QWEN4_CAPTURE_LAYER_IDS`) |

---

## 8. Cross-references

- `reports/qwen4-drafter-tap-evaluation.md` — full tap evaluation, candidate enumeration, pre-training analysis phase design.
- `reports/qwen4-drafter-dataset-target-spec.md` — volume/diversity gates the corpus must meet.
- `reports/qwen4-capture-dataset-characterization.md` — measured current-corpus baseline.
- KB `research` records `c0354a07` (corrected tap geometry) and `70260067` (checkpoint geometry map).
- `.omp/reviews/qwen4-tap-geometry-exploration.md` — verified tap mechanism exploration.