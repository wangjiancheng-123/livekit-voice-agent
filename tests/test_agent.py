import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import pytest
from jsonschema.exceptions import SchemaError

from agent import TextEvent, ToolCallEvent, ToolExecutor, ToolRegistry, ToolResultEvent, ToolSchema, build_registry
from agent.prompts import SYSTEM_PROMPT, TOOL_RULES, agent_system_prompt
from agent import ToolExecution, ToolStatus


@pytest.fixture
def executor():
    return ToolExecutor(build_registry())


def test_registry_exports_independent_function_schemas():
    registry = build_registry()
    schemas = registry.schemas()
    assert [item["function"]["name"] for item in schemas] == ["calculate", "current_time"]
    assert all(item["type"] == "function" for item in schemas)
    schemas[0]["function"]["parameters"]["required"].clear()
    assert registry.schemas()[0]["function"]["parameters"]["required"] == ["a", "operator", "b"]
    with pytest.raises(ValueError, match="unique"):
        registry.register(ToolSchema("calculate", "duplicate", {"type": "object"}), unused)
    with pytest.raises(SchemaError):
        registry.register(ToolSchema("bad", "bad schema", {"type": "object", "required": True}), unused)
    assert registry.get("bad") is None


async def unused():
    return {}


def test_events_and_prompt():
    assert asdict(TextEvent("你好")) == {"type": "text", "text": "你好"}
    call = ToolCallEvent("call-1", "calculate", "{}")
    assert asdict(call) == {"type": "tool_call", "call_id": "call-1", "name": "calculate", "arguments": "{}"}
    with pytest.raises(ValueError):
        ToolResultEvent(call.call_id, call.name)
    assert agent_system_prompt() == SYSTEM_PROMPT + "\n" + TOOL_RULES


@pytest.mark.parametrize(("op", "expected"), [("+", 10), ("-", 4), ("*", 21), ("/", 7 / 3)])
async def test_calculate(executor, op, expected):
    call = ToolCallEvent("math-1", "calculate", json.dumps({"a": 7, "operator": op, "b": 3}))
    event = await executor.execute(call)
    assert event.ok and event.result == {"value": expected}
    assert event.call_id == call.call_id and event.name == call.name
    assert json.loads(json.dumps(asdict(event)))["type"] == "tool_result"


@pytest.mark.parametrize(("zone", "offset"), [("Asia/Shanghai", 8), ("UTC", 0), ("Asia/Kathmandu", 5.75)])
async def test_current_time(executor, zone, offset):
    before = datetime.now(timezone.utc).replace(microsecond=0)
    event = await executor.execute(ToolCallEvent("clock-1", "current_time", json.dumps({"timezone": zone})))
    after = datetime.now(timezone.utc)
    assert event.ok and event.result["timezone"] == zone
    local = datetime.fromisoformat(event.result["time"])
    assert local.utcoffset() == timedelta(hours=offset)
    assert before <= local <= after


@pytest.mark.parametrize("arguments", [
    "{", "[]", "null", "{}", '{"a":1,"operator":"+"}',
    '{"a":true,"operator":"+","b":2}', '{"a":"1","operator":"+","b":2}',
    '{"a":1,"operator":"**","b":2}', '{"a":1,"operator":"+","b":2,"extra":0}',
    '{"a":1,"a":2,"operator":"+","b":3}', '{"a":NaN,"operator":"+","b":2}',
    '{"a":1e309,"operator":"+","b":2}', '{"a":1,"operator":"/","b":0}',
    '{"a":1e308,"operator":"*","b":2}',
])
async def test_invalid_calculation(executor, arguments):
    event = await executor.execute(ToolCallEvent("bad-1", "calculate", arguments))
    assert not event.ok and event.result is None
    assert event.error.code == "invalid_arguments"
    assert event.call_id == "bad-1"


@pytest.mark.parametrize("zone", ["", "Mars/Olympus", "../UTC", 123])
async def test_invalid_timezone(executor, zone):
    event = await executor.execute(ToolCallEvent("bad-2", "current_time", json.dumps({"timezone": zone})))
    assert event.error.code == "invalid_arguments"


async def test_unknown_tool_rejected_before_parsing(executor):
    event = await executor.execute(ToolCallEvent("unknown-1", "missing", "{"))
    assert event.error.code == "unknown_tool" and event.call_id == "unknown-1"


def custom_executor(handler, timeout=1):
    registry = ToolRegistry()
    registry.register(ToolSchema("custom", "test", {"type": "object", "additionalProperties": False}), handler)
    return ToolExecutor(registry, timeout_seconds=timeout)


@pytest.mark.parametrize("exception", [RuntimeError, TimeoutError])
async def test_handler_exception_is_sanitized(exception):
    async def fail():
        raise exception("internal detail")

    event = await custom_executor(fail).execute(ToolCallEvent("fail-1", "custom", "{}"))
    assert event.error.code == "execution_error"
    assert "internal detail" not in json.dumps(asdict(event))


async def test_timeout_cancels_handler_and_runs_cleanup():
    cleaned = asyncio.Event()

    async def slow():
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    event = await custom_executor(slow, timeout=0.02).execute(ToolCallEvent("slow-1", "custom", "{}"))
    assert event.error.code == "timeout" and cleaned.is_set()


async def test_late_result_after_timeout_is_not_accepted():
    async def slow():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return {"value": "late"}

    event = await custom_executor(slow, timeout=0.02).execute(ToolCallEvent("late-1", "custom", "{}"))
    assert event.error.code == "timeout" and event.result is None


async def test_caller_cancellation_propagates_and_runs_cleanup():
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def slow():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    task = asyncio.create_task(custom_executor(slow).execute(ToolCallEvent("cancel-1", "custom", "{}")))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


async def test_cancelled_wait_does_not_claim_external_job_stopped():
    started, release = asyncio.Event(), asyncio.Event()
    execution = ToolExecution("external")

    async def handler(*, execution):
        execution.external_task = asyncio.create_task(release.wait())
        started.set()
        await asyncio.shield(execution.external_task)
        return {"value": 42}

    registry = ToolRegistry()
    registry.register(ToolSchema("job", "test", {"type": "object"}), handler, external=True)
    executor = ToolExecutor(registry)
    task = asyncio.create_task(executor.execute(ToolCallEvent("external", "job", "{}"), execution))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert execution.status == ToolStatus.RUNNING
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert execution.wait_cancelled and execution.handler_done
        assert execution.external_running and execution.status == ToolStatus.UNKNOWN
        assert not executor.pending
    finally:
        release.set()
        await execution.external_task
    assert execution.external_running is False and execution.status == ToolStatus.UNKNOWN


@pytest.mark.parametrize("outcome", ["cancelled", "exception", "completed"])
async def test_external_job_must_confirm_success_even_when_handler_returns_a_dict(outcome):
    async def handler(*, execution):
        job = execution.external_task = asyncio.get_running_loop().create_future()
        if outcome == "cancelled":
            job.cancel()
        elif outcome == "exception":
            job.set_exception(RuntimeError("private failure"))
        else:
            job.set_result(42)
        return {"value": 42}

    registry = ToolRegistry()
    registry.register(ToolSchema("job", "test", {"type": "object"}), handler, external=True)
    execution = ToolExecution("external")
    result = await ToolExecutor(registry).execute(ToolCallEvent("external", "job", "{}"), execution)
    assert execution.handler_done and not execution.wait_cancelled
    if outcome == "completed":
        assert result.ok and execution.status == ToolStatus.SUCCEEDED
    else:
        assert result.status == execution.status == ToolStatus.UNKNOWN
        assert result.result is None and result.error.code == "result_unknown"
        assert "private failure" not in json.dumps(asdict(result))
    if outcome == "cancelled":
        assert execution.external_running is None


async def test_timeout_detaches_noncooperative_handler_without_accepting_late_result():
    release = asyncio.Event()
    execution = ToolExecution("late")

    async def handler():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            return {"value": 42}

    executor = custom_executor(handler, timeout=0.02)
    try:
        result = await asyncio.wait_for(executor.execute(ToolCallEvent("late", "custom", "{}"), execution), 1)
        assert result.status == ToolStatus.UNKNOWN and result.error.code == "timeout"
        assert execution.wait_cancelled and not execution.handler_done and executor.pending
    finally:
        release.set()
        await asyncio.gather(*executor.pending)
    assert execution.handler_done and execution.status == ToolStatus.UNKNOWN
    assert not executor.pending
