# Capture: `qwen4-35b-a3b-nvfp4` source structure

Generated 2026-12-13 on `gx10-node1` with `capture_source.py` (exact copy in this
directory, sha256 `3143b265…89f9b01483ee19f7fd590`… full:
`3143b265764cc7db1c02ae13bfa171a2c1ef93f00cb89f9b01483ee19f7fd590`).
Safetensors-header reads only; **no weights copied**.

Source: `/nas-1/models/qwen4/qwen4-35b-a3b-nvfp4` — 11 shards, 124,267 tensors,
`total_size` 46,861,194,748 bytes (index metadata).

## Variant-set completeness

`/nas-1/models/qwen4/` holds three variants:

| Variant | Status |
|---|---|
| `qwen4-35b-a3b-nvfp4` | **this capture** — the production NVFP4 checkpoint |
| `qwen4-35b-a3b-nvfp4-dflash2` | DFlash2 drafter (sibling dir) — captured as its own artifact below |
| `qwen4-35b-a3b-nvfp4-fp8-attn` | NOT captured — FP8-attention experimental variant |

## Tokenizer

Source ships a custom tokenizer stack: `tokenizer-compat/` (tokenizer.json
13.3 MB, vocab.json 7.0 MB, merges.txt 3.6 MB, tokenizer_config.json,
chat_template.jinja) plus root-level `tokenization_qwen4.py`, `encoding_qwen4.py`,
`tiktoken.model`, `README-tokenizer.md` and two compat tests
(`test_compat_tool_order.py`, `test_tokenization_qwen4.py`). Not part of the
weight-structure capture; small files are regenerable into the gitignored
`model-metadata/` from source when a consumer needs them.

## Geometry (headline)

- `Qwen4MoeForConditionalGeneration` / `model_type: qwen4_moe`; text config
  `qwen4_moe_text` nested under `text_config` (the generator reads it generically).
- **40 layers, all MoE** (`dense_layers` empty; `moe_layer_count` 40).
- `hidden_size` **2048**; 256 experts, top-8; `moe_intermediate_size` 512
  (`num_slots` 16 — `% 32` clean; no `_warnings`); `shared_expert_intermediate_size` 512.
- **Hybrid attention**: `layer_types` mixes `linear_attention` with
  `full_attention_interval: 4`; 16 Q heads / 2 KV heads, `head_dim` 256;
  `mamba_ssm_dtype: float32`.
- **MTP: 1 layer** — `mtp_num_hidden_layers: 1`; `text_config.mtp`:
  `{hybrid: true, num_hidden_layers: 1, rope_theta: 1e7}`;
  `num_nextn_predict_layers` is null (MTP geometry lives in the `mtp` sub-object).
  Weights: 31 BF16 tensors in shards 10–11 — shard 10 (26) the
  attention/embedding/shared-expert class; shard 11 (5 tensors, 1.62 GB) the
  **fused** expert tensors (`mlp.experts.down_proj` [256, 2048, 512] +
  `gate_up_proj` [256, 1024, 2048]) + router/hc — fused BF16, unlike the main
  layers' unfused NVFP4 experts.
- `vocab_size` 248320; `max_position_embeddings` 1048576; `tie_word_embeddings` false.
- Weight dtypes are mixed (experts-only NVFP4 W4A4 + FP8 PLE n-gram embedding;
  attention/MTP/vision BF16, per the recipe comment): F8_E4M3 30,848 / BF16 1,255 /
  F32 61,441 / U8 30,720 / I64 3.
- Experts are **unfused**: 122,880 main-model expert tensors (40 × 256 × 12
  packed parts) carried by shards 6–10, alongside the per-layer
  attention/shared-expert/hyper-connection tensors (the vision tower lands in
  shard 6 too). The script's `expert_tensor_total` of 122,882 additionally
  counts the two fused MTP expert tensors in shard 11 (see MTP bullet).
  Shards 1–5 hold the PLE n-gram embedding parts only — all 128
  `split_ngram_parts` (27/27/27/27/20 tensors per shard).
- `vision_config` declared (`qwen4_moe_vision`, depth 27, `out_hidden_size` 2048);
  text serving path unaffected.
- n-gram indexer config: `heads_per_ngram` 8, `ngram_size` 3, `indexer_budget` 2048,
  `indexer_head_dim` 128, `split_ngram_parts` 128.

## Embedded drafter — `qwen4-35b-a3b-nvfp4-dflash2` (sibling, own artifact)

`drafter/qwen4-35b-a3b-nvfp4-dflash2/structure.json`: 81 tensors, single
790,326,352-byte shard (sha256 recorded in that file). Config: 5 layers,
`hidden_size` 2048 (**matches verifier**), `intermediate_size` 6144,
`model_type: qwen3`, all layers `sliding_attention` window 2048, 16/2 heads,
`head_dim` 128. `dflash_config`: `block_size` 8,
`target_layer_ids` **[19, 23, 27, 31, 35]** (stride-4 taps ending at L-5),
`mask_token` `<|MASK|>` id 248077, `selector_rank` 256 / `selector_top_k` 16,
`draft_vocab_size` 248320 (**full verifier vocab** — the DFlash2 training
constraint, visible in the artifact). Do NOT assume reuse across variants.

## Consumers

- **Speculator-training planning**
  (`docs/blog/notes/speculators/qwen4-training-plan.md`): MTP finetune targets the
  single native MTP layer; hidden-state disk math at H=2048 — MTP final-layer-only
  ≈ 32 MB/sample at `seq_len` 8192 (≈8× cheaper per sample than the Llama-8B analog
  in the plan); 4-layer DSpark-style capture ≈ 128 MB/sample.
- **Layer selection** for DSpark-style training: dflash2's empirical taps
  `[19,23,27,31,35]` vs generic defaults (`[2, L//2, L-3]` + last → `[2, 20, 37, 39]`
  at L=40).
- **EXL3 pack**: not a consumer for this checkpoint (NVFP4 serves via vLLM);
  capture is kept for structure reference.

## Files

| File | Contents |
|---|---|
| `geometry.json` | full geometry incl. `text_config` + compact quant summary |
| `summary.json` | shard→tensors/bytes, dtype counts, expert→shard map |
| `structure.txt` | geometry + shard summary + expert map + key templates |
| `weight_map.json.gz` | full `model.safetensors.index.json` (349,291 B) |
| `tensor_inventory.jsonl.gz` | `{name,dtype,shape,shard}` per tensor (392,412 B) |
| `drafter/…/structure.json` | drafter config + tensors + file sha256 |
| `capture_source.py` | exact script that produced this capture |

`model-metadata/` is not committed (convention — see `../../README.md`).