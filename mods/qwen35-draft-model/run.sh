#!/bin/bash
set -euo pipefail

PREFIX="[qwen35-draft-model]"
info() {
  echo "$PREFIX $*"
}

EXEC_SCRIPT="/workspace/exec-script.sh"
if [ "${QWEN35_DRAFT_MODEL:-0}" != "1" ] \
   && { [ ! -f "$EXEC_SCRIPT" ] || ! grep -q 'QWEN35_DRAFT_MODEL' "$EXEC_SCRIPT" 2>/dev/null; }; then
  echo "$PREFIX inert (set QWEN35_DRAFT_MODEL=1 to activate)"
  return 0 2>/dev/null || exit 0
fi

python3 - <<'PY'
import importlib.util
import os
import tempfile

prefix = "[qwen35-draft-model]"
spec = importlib.util.find_spec("vllm.config.speculative")
if spec is None or spec.origin is None:
    raise SystemExit(f"{prefix} FAIL: cannot locate vllm.config.speculative")
with open(spec.origin) as fh:
    source = fh.read()

MARK = "# [qwen35-draft-model]"

# The draft_model arm of get_draft_hf_overrides routes through
# _apply_mtp_dict_hf_override, whose first statement is hf_config_override().
# For a qwen3_5* draft that rewrite turns the config into an MTP head, which
# is exactly what breaks a standalone full-LM drafter.
old_branch = '''        if method == "draft_model" and isinstance(target_hf_overrides, dict):
            return functools.partial(
                SpeculativeConfig._apply_mtp_dict_hf_override,
                target_hf_overrides,
                require_mtp=True,
            )
'''
new_branch = '''        if method == "draft_model" and isinstance(target_hf_overrides, dict):
            # [qwen35-draft-model] A standalone drafter is a complete language
            # model with its own model_type/architectures; do not normalize it
            # into an MTP head, or method detection rewrites draft_model to mtp
            # and Qwen3_5MTP is built against a full checkpoint.
            return functools.partial(
                SpeculativeConfig._apply_draft_model_hf_override,
                target_hf_overrides,
            )
'''

# Anchor on the tail of _apply_mtp_dict_hf_override and the following method
# definition, so the new static method lands next to the one it mirrors and
# stays a class attribute (functools.partial over it must remain picklable for
# spawned engine-core processes).
anchor = '''        return hf_config

    @staticmethod
    def compose_draft_hf_overrides(
'''
new_method = '''        return hf_config

    @staticmethod
    def _apply_draft_model_hf_override(
        target_hf_overrides: dict[str, Any],
        hf_config: PretrainedConfig,
    ) -> PretrainedConfig:
        """Apply target dict patches to a standalone draft config.

        Unlike ``_apply_mtp_dict_hf_override`` this does not run
        ``hf_config_override`` first. That normalizer rewrites every
        ``qwen3_5``/``qwen3_5_text``/``qwen3_5_moe*`` config into an MTP head
        (``model_type = "qwen3_5_mtp"``, ``architectures = ["Qwen3_5MTP"]``).
        On a draft config built from a complete drafter checkpoint, that
        rewrite makes the auto-detector pick ``method = "mtp"`` and construct
        ``Qwen3_5MTP`` -- a draft head that reads the target's embedding and
        output head -- against a model that ships its own 2560-wide embedding
        and LM head. Leaving the drafter's own ``model_type`` in place keeps
        ``method = "draft_model"``, which selects the V1 runner's
        ``DraftModelProposer`` and loads the checkpoint as published.
        """
        for key, value in target_hf_overrides.items():
            if key in {"architectures", "model_type"}:
                continue
            target = getattr(hf_config, key, None)
            if isinstance(value, dict) and target is not None:
                if isinstance(target, dict):
                    target.update(value)
                    continue
                if hasattr(target, "__dict__"):
                    for nested_key, nested_value in value.items():
                        setattr(target, nested_key, nested_value)
                    continue
            setattr(hf_config, key, value)
        return hf_config

    @staticmethod
    def compose_draft_hf_overrides(
'''

# The patched form keeps require_mtp for the mtp arm and never for draft_model.
patched_branch_count = source.count(
    "SpeculativeConfig._apply_draft_model_hf_override,\n"
    "                target_hf_overrides,\n"
    "            )\n"
)
# ``new_method`` ends with the anchor text, so anchor presence cannot tell
# pristine from patched; count the inserted definition itself.
new_method_count = source.count("def _apply_draft_model_hf_override(")

if (
    MARK in source
    and source.count(old_branch) == 0
    and patched_branch_count == 1
    and new_method_count == 1
):
    compile(source, spec.origin, "exec")
    print(f"{prefix} Patch is already applied; skipping.")
else:
    if (
        source.count(old_branch) != 1
        or source.count(anchor) != 1
        or MARK in source
        or patched_branch_count != 0
        or new_method_count != 0
    ):
        raise SystemExit(
            f"{prefix} FAIL: incompatible or partially patched anchors at "
            f"{spec.origin} (old_branch={source.count(old_branch)}, "
            f"anchor={source.count(anchor)}, mark={MARK in source}, "
            f"patched_branch={patched_branch_count}, "
            f"new_method={new_method_count}); re-derive the patch"
        )
    replacement = source.replace(old_branch, new_branch, 1)
    replacement = replacement.replace(anchor, new_method, 1)
    if replacement == source:
        raise SystemExit(f"{prefix} FAIL: patch produced no change")
    compile(replacement, spec.origin, "exec")
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(spec.origin), prefix=".speculative.", suffix=".py"
    )
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(replacement)
        os.replace(tmp_path, spec.origin)
    except BaseException:
        os.unlink(tmp_path)
        raise
    print(
        f"{prefix} Standalone draft configs keep their own model_type; "
        "MTP normalization still applies to every other draft method."
    )

print(f"{prefix} speculative.py compiles successfully at {spec.origin}.")
PY

info "draft_model bypasses qwen3_5 MTP normalization; MTP arms unchanged."
