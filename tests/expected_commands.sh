# Expected vLLM serve arguments for each recipe
# This file is used by test_recipes.sh to verify recipes match README documentation
#
# Format: Each recipe has a section with expected arguments
# Tests will verify these arguments appear in the dry-run output
#
# IMPORTANT: Keep this in sync with README.md documentation
# When updating recipes, update both README.md and this file

# ==============================================================================
# glm-4.7-flash-awq
# README Reference: Lines 186-198 (solo) and 203-218 (cluster)
# ==============================================================================
GLM_FLASH_AWQ_MODEL="cyankiwi/GLM-4.7-Flash-AWQ-4bit"
GLM_FLASH_AWQ_CONTAINER="vllm-node"
GLM_FLASH_AWQ_MOD="mods/fix-glm-4.7-flash-AWQ"
GLM_FLASH_AWQ_ARGS=(
    "--tool-call-parser glm47"
    "--reasoning-parser glm45"
    "--enable-auto-tool-choice"
    "--served-model-name glm-4.7-flash"
    "--max-model-len 202752"
    "--max-num-batched-tokens 4096"
    "--max-num-seqs 64"
    "--gpu-memory-utilization 0.8"
    "--port 8000"
    "--host 0.0.0.0"
)

# ==============================================================================
# openai-gpt-oss-120b
# README Reference: Lines 244-257 (solo) and 264-280 (cluster)
# ==============================================================================
GPT_OSS_MODEL="openai/gpt-oss-120b"
GPT_OSS_CONTAINER="vllm-node-mxfp4"
GPT_OSS_ARGS=(
    "--port 8000"
    "--host 0.0.0.0"
    "--enable-auto-tool-choice"
    "--tool-call-parser openai"
    "--reasoning-parser openai_gptoss"
    "--gpu-memory-utilization 0.8"
    "--enable-prefix-caching"
    "--load-format fastsafetensors"
    "--quantization mxfp4"
    "--mxfp4-backend CUTLASS"
    "--mxfp4-layers moe,qkv,o,lm_head"
    "--attention-backend FLASHINFER"
    "--kv-cache-dtype fp8"
    "--max-num-batched-tokens 8192"
)

# ==============================================================================
# minimax-m2-awq
# README Reference: Not explicitly documented, but based on model requirements
# ==============================================================================
MINIMAX_MODEL="QuantTrio/MiniMax-M2-AWQ"
MINIMAX_CONTAINER="vllm-node"
MINIMAX_ARGS=(
    "--port 8000"
    "--host 0.0.0.0"
    "--gpu-memory-utilization 0.8"
    "--max-model-len 128000"
    "--load-format instanttensor"
    "--enable-auto-tool-choice"
    "--tool-call-parser minimax_m2"
    "--reasoning-parser minimax_m2"
)

# ==============================================================================
# Cluster Mode Expected Arguments
# These are arguments that should appear ONLY in cluster mode
# Note: Tests use 2 nodes, so tensor_parallel = 2 (1 GPU per node)
# ==============================================================================

# glm-4.7-flash-awq cluster mode (no distributed backend - single GPU model)
GLM_FLASH_AWQ_CLUSTER_TP="1"

# openai-gpt-oss-120b is solo_only; cluster mode is tested as a rejection.

# minimax-m2-awq cluster mode (2 nodes = tp 2)
MINIMAX_CLUSTER_TP="2"
MINIMAX_CLUSTER_ARGS=()

# Qwen3.8 Flash Next cluster: device PLE is part of the generated command.
# recipes/README.md: Environment Variables and Volumes
QWEN38_FLASH_NEXT_CLUSTER_TP="2"
QWEN38_FLASH_NEXT_CLUSTER_ARGS=(
    "--additional-config '{\"ple_table_memory\":\"device\"}'"
)

# ==============================================================================
# qwen4-35b-a3b-nvfp4 (RadixArk ModelOpt NVFP4 MoE)
# recipes/qwen4-35b-a3b-nvfp4-2x-fulton.yaml
# recipes/4x-spark-cluster/qwen4-35b-a3b-nvfp4-fulton.yaml
# README Reference: Qwen4-35B-A3B-NVFP4 section
#
# Runs on vllm-node-b12x-qwen4, NOT vllm-node-b12x: the b12x vLLM registers the
# Qwen4Exp* family only, so the checkpoint's
# Qwen4MoeForConditionalGeneration fails at model resolution there.
# ==============================================================================
QWEN4_MODEL="RadixArk/Qwen4-35B-A3B-NVFP4"
QWEN4_CONTAINER="vllm-node-b12x-qwen4"
QWEN4_STAGED_SLUG="qwen4-35b-a3b-nvfp4"
QWEN4_CLUSTER_TP="2"
QWEN4_4X_CLUSTER_TP="4"
QWEN4_CLUSTER_ARGS=(
    "--kv-cache-dtype nvfp4"
    "--attention-config.indexer_kv_dtype fp8"
    "--trust-remote-code"
    "--reasoning-parser qwen4"
    "--tool-call-parser qwen4"
    "--enable-auto-tool-choice"
)
# Flags the b12x -fulton recipes carry but this vLLM build does not have (or that
# belong to the b12x loader). Inheriting any of them makes the serve die at
# argparse, so they are asserted absent rather than merely unlisted.
QWEN4_FORBIDDEN=(
    "--mamba-cache-mode"
    "b12x-kcache"
    "--enable-mfu-metrics"
    "--load-format b12x"
    "--linear-backend b12x"
)

# DFlash2 drafter arms (K=3 and the K=7 "seth variant" twins): same image and
# target as above, but FP8 KV instead of NVFP4 (the drafter is unproven
# against NVFP4 KV), the dflash speculative config, and the staged drafter
# mounted at /drafter. The K-specific spec keys are asserted per arm by
# _check_qwen4_dflash2_topology in test_recipes.sh.
QWEN4_DFLASH2_ARGS=(
    "--kv-cache-dtype fp8"
    "--attention-config.indexer_kv_dtype fp8"
    "--trust-remote-code"
    '"method":"dflash"'
    "--reasoning-parser qwen4"
    "--tool-call-parser qwen4"
    "--enable-auto-tool-choice"
)
QWEN4_DFLASH2_FORBIDDEN=(
    "--kv-cache-dtype nvfp4"
    "--mamba-cache-mode"
    "b12x-kcache"
    "--enable-mfu-metrics"
    "--load-format b12x"
    "--linear-backend b12x"
)
