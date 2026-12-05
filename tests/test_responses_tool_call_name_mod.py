"""Anchor-patch tests for mods/fix-responses-tool-call-name/run.sh.

The emitter section below is copied verbatim from the installed vLLM
artifacts and wrapped in the minimum stubs needed to import it without
vLLM, pydantic or a GPU.  Two module shapes are covered:

- V2: the four-parameter emit_simple_tool_call_open of the older
  vllm-node-b12x image (vllm 0.1.dev21830, 1283 lines).
- V3: the six-parameter shape with is_custom/call_id and the custom-tool
  branch of the vllm-node-b12x-qwen4 fulton variant (vllm
  0.1.dev26393+gf247de72b, 1408 lines).  Measured byte-for-byte against
  the module docker-cp'd out of the running container.

The event-constructor stubs validate ``name`` the way the real pydantic
models do, so the pristine source fails the same way the live server does
and the patched source has to actually fix it.
"""

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

MOD = Path(__file__).resolve().parents[1] / "mods/fix-responses-tool-call-name/run.sh"

STUBS = '''\
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from types import SimpleNamespace
from typing import Any, ClassVar, NamedTuple

StreamingResponsesResponse = Any
DeltaMessage = Any
CompletionOutput = Any
Tool = Any
ResponseOutputItem = Any
response_text_delta_event = SimpleNamespace(Logprob=object)


def random_uuid() -> str:
    return "0"


def make_tool_call_id() -> str:
    return "call_stamped"


class ValidationError(ValueError):
    pass


def _require_name(kwargs):
    if not isinstance(kwargs.get("name"), str):
        raise ValidationError("Input should be a valid string [input_value=None]")
    return kwargs


def ResponseOutputItemAddedEvent(**kwargs):
    return kwargs


def ResponseOutputItemDoneEvent(**kwargs):
    return kwargs


def ResponseFunctionCallArgumentsDeltaEvent(**kwargs):
    return kwargs


def ResponseFunctionToolCallItem(**kwargs):
    return _require_name(kwargs)


def ResponseCustomToolCall(**kwargs):
    return _require_name(kwargs)


def ResponseFunctionCallArgumentsDoneEvent(**kwargs):
    return _require_name(kwargs)


def ResponseFunctionToolCall(**kwargs):
    return _require_name(kwargs)


class ResponsesToolCallName(NamedTuple):
    name: str
    namespace: str | None = None


def build_responses_tool_call_name_map(tools):
    return {}


def resolve_responses_tool_call_name(name, tool_call_name_map=None):
    # Mirrors upstream: `name` is annotated str but carries no None guard.
    return (tool_call_name_map or {}).get(name, ResponsesToolCallName(name=name))


class _StateType(Enum):
    NONE = auto()
    CONTENT = auto()
    REASONING = auto()
    TOOL_CALL = auto()


@dataclass
class SimpleStreamingState:
    output_index: int = 0
    current_item_id: str = ""
    content_index: int = 0
    accumulated_text: str = ""
    tool_call_id: str = ""
    tool_call_name: str = ""
    tool_call_namespace: str | None = None
    tool_call_index: int | None = None
    tool_call_is_custom: bool = False
    tool_call_payload: str = ""
    tool_call_payload_end: int = 0
    has_emitted_tool_call_delta: bool = False
    current_state: _StateType = field(default_factory=lambda: _StateType.NONE)


def emit_simple_content_open(state):
    return []


def emit_simple_content_delta(state, delta, logprobs=None):
    return []


def emit_simple_content_done(state):
    return []


def emit_simple_reasoning_open(state):
    return []


def emit_simple_reasoning_delta(state, delta):
    return []


def emit_simple_reasoning_done(state):
    return []


'''

FUNC_V2 = '''\
def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str,
    index: int | None,
    namespace: str | None = None,
) -> list[StreamingResponsesResponse]:
    state.current_state = _StateType.TOOL_CALL
    state.current_item_id = random_uuid()
    state.tool_call_id = f"call_{random_uuid()}"
    state.tool_call_name = name
    state.tool_call_namespace = namespace
    state.tool_call_index = index
    state.accumulated_text = ""
    state.has_emitted_tool_call_delta = False
    return [
        ResponseOutputItemAddedEvent(
            type="response.output_item.added",
            sequence_number=-1,
            output_index=state.output_index,
            item=ResponseFunctionToolCallItem(
                type="function_call",
                id=state.current_item_id,
                call_id=state.tool_call_id,
                name=name,
                namespace=namespace,
                arguments="",
                status="in_progress",
            ),
        ),
    ]
'''

FUNC_V3 = '''\
def emit_simple_tool_call_open(
    state: SimpleStreamingState,
    name: str,
    index: int | None,
    namespace: str | None = None,
    is_custom: bool = False,
    call_id: str | None = None,
) -> list[StreamingResponsesResponse]:
    state.current_state = _StateType.TOOL_CALL
    state.current_item_id = (
        f"ctc_{random_uuid()}" if is_custom else f"fc_{random_uuid()}"
    )
    state.tool_call_id = call_id or make_tool_call_id()
    state.tool_call_name = name
    state.tool_call_namespace = namespace
    state.tool_call_index = index
    state.tool_call_is_custom = is_custom
    state.tool_call_payload = ""
    state.tool_call_payload_end = 0
    state.accumulated_text = ""
    item: ResponseOutputItem
    if is_custom:
        item = ResponseCustomToolCall(
            type="custom_tool_call",
            id=state.current_item_id,
            call_id=state.tool_call_id,
            name=name,
            input="",
        )
    else:
        item = ResponseFunctionToolCallItem(
            type="function_call",
            id=state.current_item_id,
            call_id=state.tool_call_id,
            name=name,
            namespace=namespace,
            arguments="",
            status="in_progress",
        )
    return [
        ResponseOutputItemAddedEvent(
            type="response.output_item.added",
            sequence_number=-1,
            output_index=state.output_index,
            item=item,
        ),
    ]
'''

# Shared tail: delta/done emitters, handler table, and the processor.
# The fixture processor's open() mirrors the pre-V3 call shape; V3
# behaviour is exercised at the emitter level, where this mod patches.
REST = '''\

def emit_simple_tool_call_delta(
    state: SimpleStreamingState,
    delta: str,
) -> list[StreamingResponsesResponse]:
    state.accumulated_text += delta
    state.has_emitted_tool_call_delta = True
    return [
        ResponseFunctionCallArgumentsDeltaEvent(
            type="response.function_call_arguments.delta",
            sequence_number=-1,
            output_index=state.output_index,
            item_id=state.current_item_id,
            delta=delta,
        )
    ]


def emit_simple_tool_call_done(
    state: SimpleStreamingState,
) -> list[StreamingResponsesResponse]:
    events: list[StreamingResponsesResponse] = []
    if state.has_emitted_tool_call_delta:
        events.append(
            ResponseFunctionCallArgumentsDoneEvent(
                type="response.function_call_arguments.done",
                sequence_number=-1,
                output_index=state.output_index,
                item_id=state.current_item_id,
                arguments=state.accumulated_text,
                name=state.tool_call_name,
            )
        )
    events.append(
        ResponseOutputItemDoneEvent(
            type="response.output_item.done",
            sequence_number=-1,
            output_index=state.output_index,
            item=ResponseFunctionToolCall(
                type="function_call",
                name=state.tool_call_name,
                namespace=state.tool_call_namespace,
                arguments=state.accumulated_text,
                status="completed",
                id=state.current_item_id,
                call_id=state.tool_call_id,
            ),
        ),
    )
    state.output_index += 1
    state.tool_call_namespace = None
    state.current_state = _StateType.NONE
    return events


class _StateHandlers(NamedTuple):
    """Tuple for each state: open(start), delta(chunk), done(finish)."""

    open_fn: Callable[..., list[StreamingResponsesResponse]]
    delta_fn: Callable[..., list[StreamingResponsesResponse]]
    done_fn: Callable[..., list[StreamingResponsesResponse]]


class SimpleStreamingEventProcessor:
    _STATE_HANDLERS: ClassVar[dict[_StateType, _StateHandlers]] = {
        _StateType.CONTENT: _StateHandlers(
            emit_simple_content_open,
            emit_simple_content_delta,
            emit_simple_content_done,
        ),
        _StateType.REASONING: _StateHandlers(
            emit_simple_reasoning_open,
            emit_simple_reasoning_delta,
            emit_simple_reasoning_done,
        ),
        _StateType.TOOL_CALL: _StateHandlers(
            emit_simple_tool_call_open,
            emit_simple_tool_call_delta,
            emit_simple_tool_call_done,
        ),
    }

    def __init__(
        self,
        state: SimpleStreamingState | None = None,
        tools: list[Tool] | None = None,
    ) -> None:
        self.state = state or SimpleStreamingState()
        self.tool_call_name_map = build_responses_tool_call_name_map(tools)

    def open(
        self, target_state: _StateType, tool_call: Any = None
    ) -> list[StreamingResponsesResponse]:
        """Open a new state and emit its 'added' / 'open' event sequence."""
        handlers = self._STATE_HANDLERS[target_state]
        if target_state == _StateType.TOOL_CALL:
            assert tool_call is not None
            call_name = resolve_responses_tool_call_name(
                tool_call.function.name,
                tool_call_name_map=self.tool_call_name_map,
            )
            return handlers.open_fn(
                self.state,
                call_name.name,
                tool_call.index,
                call_name.namespace,
            )
        return handlers.open_fn(self.state)

    def emit_delta(
        self,
        delta_message: DeltaMessage,
        output: CompletionOutput,
        get_logprobs: Callable[
            [CompletionOutput], list[response_text_delta_event.Logprob]
        ]
        | None = None,
    ) -> list[StreamingResponsesResponse]:
        """Emit incremental events for the current state from the delta."""
        handlers = self._STATE_HANDLERS[self.state.current_state]

        if self.state.current_state == _StateType.TOOL_CALL:
            assert delta_message.tool_calls is not None
            combined_args = ""
            for tc in delta_message.tool_calls:
                if tc.function is not None and tc.function.arguments:
                    combined_args += tc.function.arguments
            if combined_args:
                return handlers.delta_fn(self.state, combined_args)
            return []
        return []
'''

SOURCE_V2 = STUBS + FUNC_V2 + REST
SOURCE_V3 = STUBS + FUNC_V3 + REST


def _tool_call_delta(name, arguments):
    return SimpleNamespace(
        tool_calls=[SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))]
    )


def _tool_call(name):
    return SimpleNamespace(function=SimpleNamespace(name=name), index=0)


class _ModTestCase(unittest.TestCase):
    source = SOURCE_V2

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        current = self.root
        for part in ("vllm", "entrypoints", "openai", "responses"):
            current = current / part
            current.mkdir(parents=True, exist_ok=True)
            (current / "__init__.py").write_text("")
        self.module_path = current / "streaming_events.py"
        self.module_path.write_text(self.source)
        self.addCleanup(self._tmp.cleanup)

    def _load(self, name):
        spec = importlib.util.spec_from_file_location(name, self.module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _run_mod(self):
        return subprocess.run(
            ["bash", str(MOD)],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "FIX_RESPONSES_TOOL_CALL_NAME": "1", "PYTHONPATH": str(self.root)},
        )

    def _apply(self):
        result = self._run_mod()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result


class ResponsesToolCallNameV2ModTest(_ModTestCase):
    source = SOURCE_V2

    def test_pristine_emitter_raises_on_nameless_tool_call(self):
        """Red-before witness: the unpatched emitter kills the stream."""
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        with self.assertRaises(module.ValidationError):
            module.emit_simple_tool_call_open(state, None, 0, None)

    def test_mod_is_inert_without_the_flag(self):
        result = subprocess.run(
            ["bash", str(MOD)],
            capture_output=True,
            text=True,
            check=False,
            env={k: v for k, v in os.environ.items() if k != "FIX_RESPONSES_TOOL_CALL_NAME"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("inert", result.stdout)
        self.assertEqual(self.module_path.read_text(), self.source)

    def test_mod_fails_closed_on_incompatible_anchors(self):
        self.module_path.write_text(self.source.replace("combined_args += tc.function.arguments", "combined_args += ''"))
        result = self._run_mod()
        self.assertNotEqual(result.returncode, 0)
        output = result.stdout + result.stderr
        self.assertIn("FAIL", output)
        self.assertIn("re-derive the patch", output)
        self.assertIn("emit_delta anchor found 0 times, expected 1", output)

    def test_mod_fails_on_a_partially_patched_source(self):
        """One hunk already applied must not let the second one no-op silently."""
        self.module_path.write_text(
            self.source.replace(
                "def emit_simple_tool_call_open(\n"
                "    state: SimpleStreamingState,\n"
                "    name: str,\n",
                "def emit_simple_tool_call_open(\n"
                "    state: SimpleStreamingState,\n"
                "    name: str | None,\n",
            )
        )
        result = self._run_mod()
        self.assertNotEqual(result.returncode, 0)
        output = result.stdout + result.stderr
        self.assertIn("FAIL", output)
        self.assertIn("exactly one open-shape anchor must match once (v2=0, v3=0)", output)

    def test_mod_applies_once_and_is_idempotent(self):
        first = self._apply()
        self.assertIn("Applied", first.stdout)
        second = self._run_mod()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertIn("already applied", second.stdout)
        self.assertIn('name = name or ""', self.module_path.read_text())

    def test_patched_open_coerces_a_missing_name(self):
        self._apply()
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        events = module.emit_simple_tool_call_open(state, None, 0, None)
        self.assertEqual(events[0]["item"]["name"], "")
        self.assertEqual(state.tool_call_name, "")
        self.assertIs(state.current_state, module._StateType.TOOL_CALL)

    def test_patched_open_keeps_a_real_name(self):
        self._apply()
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        events = module.emit_simple_tool_call_open(state, "get_weather", 0, None)
        self.assertEqual(events[0]["item"]["name"], "get_weather")
        self.assertEqual(state.tool_call_name, "get_weather")

    def test_patched_open_recovers_the_name_through_processor_open(self):
        self._apply()
        module = self._load("v2_streaming_events")
        processor = module.SimpleStreamingEventProcessor()
        events = processor.open(module._StateType.TOOL_CALL, _tool_call(None))
        self.assertEqual(events[0]["item"]["name"], "")
        self.assertEqual(processor.state.tool_call_name, "")

    def test_patched_emit_delta_recovers_name_without_dropping_arguments(self):
        self._apply()
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        state.current_state = module._StateType.TOOL_CALL
        processor = module.SimpleStreamingEventProcessor(state=state)
        events = processor.emit_delta(_tool_call_delta("get_weather", '{"city":"SF"}'), None)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["delta"], '{"city":"SF"}')
        self.assertEqual(state.tool_call_name, "get_weather")
        self.assertEqual(state.accumulated_text, '{"city":"SF"}')
        done = module.emit_simple_tool_call_done(state)
        self.assertEqual(done[0]["name"], "get_weather")
        self.assertEqual(done[0]["arguments"], '{"city":"SF"}')
        self.assertEqual(done[1]["item"]["name"], "get_weather")

    def test_patched_emit_delta_does_not_clobber_a_recovered_name(self):
        self._apply()
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        state.current_state = module._StateType.TOOL_CALL
        state.tool_call_name = "get_weather"
        processor = module.SimpleStreamingEventProcessor(state=state)
        events = processor.emit_delta(_tool_call_delta(None, '{"city":"SF"}'), None)
        self.assertEqual(events[0]["delta"], '{"city":"SF"}')
        self.assertEqual(state.tool_call_name, "get_weather")
        done = module.emit_simple_tool_call_done(state)
        self.assertEqual(done[0]["name"], "get_weather")

    def test_patched_emit_delta_keeps_arguments_when_name_never_arrives(self):
        self._apply()
        module = self._load("v2_streaming_events")
        state = module.SimpleStreamingState()
        state.current_state = module._StateType.TOOL_CALL
        processor = module.SimpleStreamingEventProcessor(state=state)
        for chunk in ('{"city"', ':"SF"}'):
            events = processor.emit_delta(_tool_call_delta(None, chunk), None)
            self.assertEqual(events[0]["delta"], chunk)
        self.assertEqual(state.accumulated_text, '{"city":"SF"}')
        self.assertEqual(state.tool_call_name, "")
        done = module.emit_simple_tool_call_done(state)
        self.assertEqual(done[0]["name"], "")
        self.assertEqual(done[1]["item"]["arguments"], '{"city":"SF"}')


class ResponsesToolCallNameV3ModTest(_ModTestCase):
    """The vllm-node-b12x-qwen4 fulton variant's six-parameter emitter."""

    source = SOURCE_V3

    def test_v3_pristine_emitter_raises_on_nameless_tool_call(self):
        module = self._load("v3_streaming_events")
        state = module.SimpleStreamingState()
        with self.assertRaises(module.ValidationError):
            module.emit_simple_tool_call_open(state, None, 0, None, False, None)

    def test_v3_mod_applies_once_and_is_idempotent(self):
        first = self._apply()
        self.assertIn("Applied", first.stdout)
        second = self._run_mod()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertIn("already applied", second.stdout)
        patched = self.module_path.read_text()
        self.assertIn('name = name or ""', patched)
        self.assertIn("is_custom: bool = False,", patched)

    def test_v3_patched_open_coerces_missing_name_on_both_branches(self):
        self._apply()
        module = self._load("v3_streaming_events")
        state = module.SimpleStreamingState()
        events = module.emit_simple_tool_call_open(state, None, 0, None, False, None)
        self.assertEqual(events[0]["item"]["name"], "")
        self.assertEqual(events[0]["item"]["type"], "function_call")
        state2 = module.SimpleStreamingState()
        events2 = module.emit_simple_tool_call_open(state2, None, 0, None, True, "call_pre")
        self.assertEqual(events2[0]["item"]["name"], "")
        self.assertEqual(events2[0]["item"]["type"], "custom_tool_call")
        self.assertEqual(events2[0]["item"]["call_id"], "call_pre")

    def test_v3_patched_open_keeps_real_names(self):
        self._apply()
        module = self._load("v3_streaming_events")
        state = module.SimpleStreamingState()
        events = module.emit_simple_tool_call_open(state, "get_weather", 0, None, False, None)
        self.assertEqual(events[0]["item"]["name"], "get_weather")
        self.assertEqual(state.tool_call_name, "get_weather")
        state2 = module.SimpleStreamingState()
        events2 = module.emit_simple_tool_call_open(state2, "run_shell", 0, None, True, None)
        self.assertEqual(events2[0]["item"]["name"], "run_shell")
        self.assertTrue(state2.tool_call_is_custom)

    def test_v3_patched_emit_delta_recovers_name_without_dropping_arguments(self):
        self._apply()
        module = self._load("v3_streaming_events")
        state = module.SimpleStreamingState()
        state.current_state = module._StateType.TOOL_CALL
        processor = module.SimpleStreamingEventProcessor(state=state)
        events = processor.emit_delta(_tool_call_delta("get_weather", '{"city":"SF"}'), None)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["delta"], '{"city":"SF"}')
        self.assertEqual(state.tool_call_name, "get_weather")
        self.assertEqual(state.accumulated_text, '{"city":"SF"}')


if __name__ == "__main__":
    unittest.main()
