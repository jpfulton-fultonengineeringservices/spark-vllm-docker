#!/bin/bash
set -euo pipefail

PREFIX="[fix-responses-tool-call-name]"
info() {
  echo "$PREFIX $*"
}

EXEC_SCRIPT="/workspace/exec-script.sh"
if [ "${FIX_RESPONSES_TOOL_CALL_NAME:-0}" != "1" ] \
   && { [ ! -f "$EXEC_SCRIPT" ] || ! grep -q 'FIX_RESPONSES_TOOL_CALL_NAME' "$EXEC_SCRIPT" 2>/dev/null; }; then
  echo "$PREFIX inert (set FIX_RESPONSES_TOOL_CALL_NAME=1 to activate)"
  return 0 2>/dev/null || exit 0
fi

python3 - <<'PY'
import importlib.util
from pathlib import Path

prefix = "[fix-responses-tool-call-name]"
spec = importlib.util.find_spec(
    "vllm.entrypoints.openai.responses.streaming_events"
)
if spec is None or spec.origin is None:
    raise SystemExit(
        f"{prefix} FAIL: cannot locate "
        "vllm.entrypoints.openai.responses.streaming_events"
    )
path = Path(spec.origin)
source = path.read_text()

# Upstream grew a second emit_simple_tool_call_open shape (vLLM >= the fulton
# variant's build: is_custom/call_id parameters and a custom-tool branch).
# The two open anchors are mutually exclusive: exactly one may match.
open_v2_anchor = '''def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str,
    index: int | None,
    namespace: str | None = None,
) -> list[StreamingResponsesResponse]:
    state.current_state = _StateType.TOOL_CALL
'''
open_v2_patched = '''def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str | None,
    index: int | None,
    namespace: str | None = None,
) -> list[StreamingResponsesResponse]:
    # A tool parser can hand us a tool call whose function.name is still
    # None (partial first chunk, or a parser that never emits a name).
    # ResponseFunctionToolCallItem requires a string, and raising here kills
    # the whole SSE stream mid-body, so coerce to "" and let the state
    # machine keep running; emit_delta() recovers a name if one shows up.
    name = name or ""
    state.current_state = _StateType.TOOL_CALL
'''
open_v3_anchor = '''def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str,
    index: int | None,
    namespace: str | None = None,
    is_custom: bool = False,
    call_id: str | None = None,
) -> list[StreamingResponsesResponse]:
    state.current_state = _StateType.TOOL_CALL
'''
open_v3_patched = '''def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str | None,
    index: int | None,
    namespace: str | None = None,
    is_custom: bool = False,
    call_id: str | None = None,
) -> list[StreamingResponsesResponse]:
    # A tool parser can hand us a tool call whose function.name is still
    # None (partial first chunk, or a parser that never emits a name).
    # Both item builders require a string, and raising here kills the whole
    # SSE stream mid-body, so coerce to "" and let the state machine keep
    # running; emit_delta() recovers a name if one shows up.
    name = name or ""
    state.current_state = _StateType.TOOL_CALL
'''
delta_anchor = '''        if self.state.current_state == _StateType.TOOL_CALL:
            assert delta_message.tool_calls is not None
            combined_args = ""
            for tc in delta_message.tool_calls:
                if tc.function is not None and tc.function.arguments:
                    combined_args += tc.function.arguments
'''
delta_patched = '''        if self.state.current_state == _StateType.TOOL_CALL:
            assert delta_message.tool_calls is not None
            combined_args = ""
            for tc in delta_message.tool_calls:
                if tc.function is not None:
                    # Recover a name that the opening delta did not carry.
                    if tc.function.name and not self.state.tool_call_name:
                        self.state.tool_call_name = tc.function.name
                    if tc.function.arguments:
                        combined_args += tc.function.arguments
'''
open_pairs = ((open_v2_anchor, open_v2_patched), (open_v3_anchor, open_v3_patched))

if delta_patched in source and any(patched in source for _, patched in open_pairs):
    compile(source, str(path), "exec")
    print(f"{prefix} Patch is already applied; skipping.")
    raise SystemExit(0)

problems = []
matches = [
    (anchor, patched) for anchor, patched in open_pairs if source.count(anchor) == 1
]
if len(matches) != 1:
    counts = ", ".join(
        f"{'v2' if anchor is open_v2_anchor else 'v3'}={source.count(anchor)}"
        for anchor, _ in open_pairs
    )
    problems.append(f"exactly one open-shape anchor must match once ({counts})")
if source.count(delta_anchor) != 1:
    problems.append(f"emit_delta anchor found {source.count(delta_anchor)} times, expected 1")
if source.count("def emit_simple_tool_call_open(") != 1:
    problems.append("emit_simple_tool_call_open is not defined exactly once")
if problems:
    raise SystemExit(
        f"{prefix} FAIL: incompatible or partially patched Responses "
        f"streaming tool-call anchors at {path}:\n  "
        + "\n  ".join(problems)
        + "\n  re-derive the patch"
    )

open_anchor, open_patched = matches[0]
pristine = source
source = source.replace(open_anchor, open_patched, 1)
source = source.replace(delta_anchor, delta_patched, 1)

# Post-patch obligations: a partially applied or duplicated patch must fail
# loudly here instead of writing a file that silently no-ops at runtime.
# Counts are asserted as a delta against the pristine source so an unrelated
# pre-existing occurrence elsewhere in the module cannot fail-close the mod.
problems = []
for marker in (
    '    name = name or ""',
    "                    if tc.function.name and not self.state.tool_call_name:",
    "                        self.state.tool_call_name = tc.function.name",
):
    added = source.count(marker) - pristine.count(marker)
    if added != 1:
        problems.append(f"marker {marker.strip()!r} added {added} times, expected 1")
for label, anchor in (
    ("open shape", open_anchor),
    ("emit_delta", delta_anchor),
):
    if anchor in source:
        problems.append(f"{label} still carries the unpatched anchor")
if source.count("def emit_simple_tool_call_open(") != 1:
    problems.append("emit_simple_tool_call_open is not defined exactly once")
try:
    compile(source, str(path), "exec")
except SyntaxError as error:
    problems.append(f"patched source does not compile: {error}")
if problems:
    raise SystemExit(
        f"{prefix} FAIL: incompatible or partially patched Responses "
        f"streaming tool-call patch at {path}:\n  "
        + "\n  ".join(problems)
        + "\n  re-derive the patch"
    )

path.write_text(source)
print(f"{prefix} Applied nameless tool-call name guard and late name recovery.")

print(f"{prefix} streaming_events.py compiles successfully at {path}.")
PY

info "Responses SSE tool-call items tolerate a missing function name; streams no longer abort mid-body."
