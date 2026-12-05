# Responses Tool-Call Name Guard

Runtime-only opt-in mod for the Responses API (`/v1/responses`,
`stream=true`) simple, non-Harmony streaming path. Without guard, a tool
parser that hands the emitter a tool call whose `function.name` is still
`None` -- a partial first chunk, an arguments-only chunk that re-opens the
state after interleaved reasoning/content, or a parser that never emits a
name -- aborts the whole stream.

Root cause: `open()` builds the item through
`resolve_responses_tool_call_name(tool_call.function.name, ...)`, which has
no `None` guard, and passes the result to
`ResponseFunctionToolCallItem(name=...)`. That pydantic model requires a
string, so it raises `Input should be a valid string
[type=string_type, input_value=None, input_type=NoneType]` inside the
ASGI generator. Starlette has already committed the `200` and flushed
earlier events, so the client gets a truncated body -- surfaced upstream as
`TransferEncodingError` / `ReadError` with no `response.completed` event --
and the response is lost. Upstream issue `vllm-project/vllm#70053` is still
open and this defect is unfixed upstream. The two open PRs referenced there
(`#52418`, `#55371`) sit on this same emitter module and its test, neither is
merged, and their titles describe ordering the tool-call tail rather than
tolerating a missing name. Treat this mod as a carry-forward until one of
them lands.

Coercing at the top of `emit_simple_tool_call_open()` (so the state keeps a
usable name) rather than refusing to open -- returning `[]` -- is
deliberate: `emit_delta()` returns `[]` while `current_state` is `NONE`, so
argument deltas arriving before the name would be silently dropped and the
tool call would come back with truncated arguments. Empty name plus late
recovery in `emit_delta()` keeps every argument byte and degrades only the
name. No sampling, parser or tool-selection behaviour changed; a normal
tool call with a name is patched-free identical.

`run.sh` requires `FIX_RESPONSES_TOOL_CALL_NAME=1` in environment, or flag
in `/workspace/exec-script.sh`. Mods run before native `launch-cluster.sh`
copies exec script, so initial native launches must pass flag as container
environment argument. CCI passes recipe environment as container `-e`
arguments before mod application. No `.patch` file ships with this mod:
runner performs exact anchor replacements, fails closed on incompatible or
partially patched source, compiles result before writing, and is
idempotent.

## Limits

Proof is unit-level only: `tests/test_responses_tool_call_name_mod.py`
exercises the patched emitter against a fixture copy of the emitter section,
without vLLM, pydantic, a model or a GPU. It does not establish behaviour
for a live serve.

Residual limitations, accepted with the fix:

- A tool call whose name never arrives is delivered with `name: ""` -- a
  wrong-but-parseable call, so the client sees an unknown function rather
  than a dropped stream.
- A name recovered late by `emit_delta()` is not re-resolved through the
  namespace map, so a namespaced tool keeps `namespace: None` on both the
  added item and the done event.
