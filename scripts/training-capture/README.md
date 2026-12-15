# training-capture — on-policy corpora + hidden-state offload for speculator training

Wiring that turns live qwen4 traffic and a dedicated capture placement into
training artifacts on NAS, with provenance. Companion to
`mods/qwen4-extract-hidden-states-capture`.

Speculator training (MTP finetune, DSpark, DFlash2) needs two artifact classes
(see `docs/blog/notes/speculators/qwen4-training-plan.md`, "Sample capture —
the on-policy requirement"):

1. **On-policy text corpus** — prompt + completion pairs produced by the target
   under the serving configuration. Route B (direct-completion capture) from the
   gateway's request/response log.
2. **Extracted hidden states** — target aux activations at tapped layers, from a
   dedicated capture placement running `extract_hidden_states`.

## Pieces

| File | Runs | Purpose |
|---|---|---|
| `extract_corpus.py` | dell (gateway DB) | Pull prompt+completion from LiteLLM SpendLogs → JSONL + manifest on NAS. Excludes reasoning/tool items. |
| `offload_hidden_states.py` | capture container / extractor | Write captured hidden states to NAS as safetensors shards + `provenance.json`. |
| `../recipes/4x-spark-cluster/qwen4-35b-a3b-nvfp4-capture-fulton.yaml` | CCI placement | Dedicated capture arm (target + `extract_hidden_states`, k=1, greedy, no drafter). |
| `../../mods/qwen4-extract-hidden-states-capture/` | image build | Admit `extract_hidden_states` to the Qwen4Exp allowlist. |

## NAS layout

```
/nas-1/models/qwen4/training-corpus/
  corpus-<ts>.jsonl          # on-policy text (extract_corpus.py)
  manifest-<ts>.json         # provenance: source, counts, exclusions, privacy note
  hidden-states/
    run-<id>/
      hidden-states-<id>.safetensors   # h<layer_id> tensors [num_tokens, H] BF16
      provenance.json                  # model_id, recipe, image, layer_ids, dtype, sha256/shard
```

## Workflow

1. **Corpus (concurrent with traffic, zero serving impact):** run
   `extract_corpus.py --model-filter 'cluster-placement-qwen4-35b-a3b-nvfp4'
   --since '24 hours' --out /nas-1/models/qwen4/training-corpus`. Reads the
   gateway DB only; does not touch placements.
2. **Hidden states (dedicated placement):** boot the capture recipe on a free
   cohort, drive representative traffic (replay the corpus or run prompts), then
   offload: `offload_hidden_states.py --tensor <capture> --layer-ids 39 --out
   .../hidden-states --model-id <placement> --recipe <recipe> --corpus-manifest
   <manifest>`.
3. **Train:** point the speculators/ModelOpt run at the NAS corpus + hidden
   states. Hidden states are joinable to text by request/session via the
   manifests.

## Privacy

Agentic traffic may contain personal / financial / home-automation content.
`extract_corpus.py` does NOT scrub — it copies what the gateway logged to a
private NAS path. Review before any export or HF upload. Reasoning chains are
excluded by default (they are agent meta-commentary, not target output).

## Provenance contract

Every artifact carries a manifest: source placement (model_id/recipe/image_id),
target geometry (tapped layer_ids, hidden_size), capture parameters (dtype,
method, token counts, step window), and sha256 per shard. `provenance.json` is
written atomically after the last shard.