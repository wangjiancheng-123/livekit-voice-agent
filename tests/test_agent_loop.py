import asyncio
import json
from contextlib import aclosing

import httpx
import pytest
import pytest_asyncio

from agent import (
    AgentLoop, AgentLoopError, ChatFinishEvent, TextEvent, ToolCallEvent, ToolExecutor, ToolStatus,
    ToolRegistry, ToolResultEvent, ToolSchema, build_registry,
)
from agent.prompts import agent_system_prompt
from voice.chat_stream import ChatStreamError
from voice.config import Settings
from voice.providers import Real

USER = [{"role": "user", "content": "请帮忙计算"}]
ARGS = '{"a":7,"operator":"*","b":6}'
DONE = b"data: [DONE]\n\n"


def sse(delta, reason=None):
    packet = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
    return b"data: " + json.dumps(packet, ensure_ascii=False).encode() + b"\r\n\r\n"


def fragment(index, call_id=None, name=None, args=None):
    return {"index": index, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": args}}


def tool_response(*calls, tokens=12):
    usage = json.dumps({"choices": [], "usage": {"completion_tokens": tokens}}).encode()
    return sse({"tool_calls": list(calls)}, "tool_calls") + b"data: " + usage + b"\n\n" + DONE


def answer(text="结果是42。"):
    return sse({"content": text}) + sse({}, "stop") + DONE


class Chunks(httpx.AsyncByteStream):
    def __init__(self, content):
        self.content = content
        self.closed = False

    async def __aiter__(self):
        # Split HTTP chunks independently of UTF-8 and SSE boundaries.
        for pos in range(0, len(self.content), 7):
            yield self.content[pos:pos + 7]

    async def aclose(self):
        self.closed = True


@pytest_asyncio.fixture
async def backend():
    provider = Real.__new__(Real)
    provider.settings = Settings(llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)
    requests = []
    responses = []

    def respond(request):
        requests.append(json.loads(request.content))
        stream = responses.pop(0)
        return httpx.Response(200, stream=Chunks(stream) if isinstance(stream, bytes) else stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as provider.http:
        yield provider, requests, responses


async def collect(loop, **kwargs):
    async with aclosing(loop.run(USER, **kwargs)) as stream:
        return [event async for event in stream]


async def test_text_stream_and_prompt(backend):
    provider, requests, responses = backend
    responses.append(sse({"content": "你好"}) + sse({"content": "，朋友。"}, "stop") + DONE)
    events = await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())))
    assert events == [TextEvent("你好"), TextEvent("，朋友。")]
    assert requests[0]["messages"] == [{"role": "system", "content": agent_system_prompt()}, *USER]
    assert requests[0]["stream"] and requests[0]["tool_stream"]
    assert requests[0]["enable_thinking"] is False
    assert requests[0]["tool_choice"] == "auto"
    assert requests[0]["tools"] == build_registry().schemas()


@pytest.mark.parametrize("agent", [True, False])
async def test_multiline_sse_and_comments(backend, agent):
    provider, _, responses = backend
    responses.append(b"\xef\xbb\xbf: comment\r\nevent: message\r\n"
                     b'data: {"choices":[{"index":0,\r\n'
                     b'data: "delta":{"content":"ok"},"finish_reason":"stop"}]}\r\n\r\n' + DONE)
    if agent:
        events = [event async for event in provider.chat_events(USER)]
        assert events == [TextEvent("ok"), ChatFinishEvent("stop")]
    else:
        assert [event async for event in provider.chat(USER)] == ["ok"]
    assert not provider.llm_slots.locked()


async def test_sse_multiline_size_limit_and_incomplete_event(backend):
    provider, _, responses = backend
    responses.extend([b"data: " + b"x" * 9000 + b"\ndata: " + b"x" * 9000 + b"\n\n",
                      answer().removesuffix(b"\n")])
    with pytest.raises(ValueError, match="size limit"):
        await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())))
    with pytest.raises(ChatStreamError, match="before"):
        await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())))
    assert not provider.llm_slots.locked()


async def test_duplicate_id_in_later_round_rejects_entire_batch(backend):
    provider, requests, responses = backend
    responses.extend([tool_response(fragment(0, "a", "calculate", ARGS)),
                      tool_response(fragment(0, "b", "calculate", ARGS),
                                    fragment(1, "a", "calculate", ARGS))])
    executions = {}
    with pytest.raises(AgentLoopError, match="duplicate_call_id"):
        await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())), executions=executions)
    assert list(executions) == ["a"] and len(requests) == 2
    assert not provider.llm_slots.locked()


async def test_cancel_before_dispatch_marks_all_unstarted_calls(backend):
    provider, _, responses = backend
    responses.append(tool_response(fragment(0, "a", "calculate", ARGS), fragment(1, "b", "calculate", ARGS)))
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()))
    executions = {}
    async with aclosing(loop.run(USER, executions=executions)) as stream:
        assert isinstance(await anext(stream), ToolCallEvent)
        assert all(item.status == ToolStatus.PENDING for item in executions.values())
        assert not provider.llm_slots.locked()
    assert all(item.status == ToolStatus.CANCELLED for item in executions.values())
    assert not loop.executor.pending


async def test_single_call_and_complete_context(backend):
    provider, requests, responses = backend
    call = fragment(0, "id-1", "calculate", ARGS)
    responses.extend([tool_response(call), answer()])
    choice = {"type": "function", "function": {"name": "calculate"}}
    events = await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())), tool_choice=choice)
    assert events == [ToolCallEvent("id-1", "calculate", ARGS),
                      ToolResultEvent("id-1", "calculate", {"value": 42}), TextEvent("结果是42。")]
    assert requests[0]["tool_choice"] == choice and requests[1]["tool_choice"] == "auto"
    assistant, tool = requests[1]["messages"][-2:]
    assert assistant == {"role": "assistant", "content": None,
                         "tool_calls": [{"id": "id-1", "type": "function", "function": call["function"]}]}
    assert tool["role"] == "tool" and tool["tool_call_id"] == "id-1"
    assert json.loads(tool["content"]) == {"ok": True, "result": {"value": 42}, "error": None}
    assert requests[1]["tools"] == requests[0]["tools"]


async def test_interleaved_name_and_argument_fragments(backend):
    provider, _, responses = backend
    responses.append(
        sse({"content": "我来算。", "tool_calls": [
            fragment(1, "second", "current_", '{"time'), fragment(0, "first", "cal", ARGS[:8])]})
        + tool_response(fragment(0, "", "culate", ARGS[8:]), fragment(1, None, "time", 'zone":"UTC"}'))
    )
    events = [event async for event in provider.chat_events(USER)]
    assert events == [TextEvent("我来算。"), ToolCallEvent("first", "calculate", ARGS),
                      ToolCallEvent("second", "current_time", '{"timezone":"UTC"}'),
                      ChatFinishEvent("tool_calls", 12)]


async def test_multiple_calls_run_serially_and_return_in_order(backend):
    provider, requests, responses = backend
    order = []

    async def record(value):
        order.append(("start", value))
        await asyncio.sleep(0)
        order.append(("end", value))
        return {"value": value}

    registry = ToolRegistry()
    registry.register(ToolSchema("record", "test", {"type": "object"}), record)
    responses.extend([tool_response(fragment(1, "b", "record", '{"value":2}'),
                                    fragment(0, "a", "record", '{"value":1}')), answer()])
    events = await collect(AgentLoop(provider.chat_events, ToolExecutor(registry)))
    assert order == [("start", 1), ("end", 1), ("start", 2), ("end", 2)]
    assert [event.type for event in events] == ["tool_call", "tool_result", "tool_call", "tool_result", "text"]
    assert [item["tool_call_id"] for item in requests[-1]["messages"][-2:]] == ["a", "b"]


async def test_multiple_rounds_and_cumulative_budget(backend):
    provider, requests, responses = backend
    responses.extend([tool_response(fragment(0, "a", "calculate", ARGS), tokens=12),
                      tool_response(fragment(0, "b", "calculate", '{"a":42,"operator":"+","b":5}'), tokens=9),
                      answer("47")])
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()), max_tokens=32, max_total_tokens=40)
    events = await collect(loop)
    assert [item.result["value"] for item in events if isinstance(item, ToolResultEvent)] == [42, 47]
    assert events[-1] == TextEvent("47")
    assert [request["max_tokens"] for request in requests] == [32, 28, 19]
    assert [item["role"] for item in requests[-1]["messages"]] == ["system", "user", "assistant", "tool",
                                                                       "assistant", "tool"]
    assert USER == [{"role": "user", "content": "请帮忙计算"}]


@pytest.mark.parametrize("payload", [
    tool_response(fragment(0, "a", "calculate", ARGS), fragment(1, "b", "calculate", '{"a":')),
    tool_response(fragment(0, "a", "calculate", ARGS)).removesuffix(DONE),
    sse({"tool_calls": [fragment(0, "a", "calculate", ARGS)]}) + DONE,
    sse({"tool_calls": [fragment(0, "a", "calculate", ARGS)]}, "length") + DONE,
    sse({"tool_calls": [fragment(0, "a", "calculate", ARGS)]}, "stop") + DONE,
    tool_response(fragment(0, None, "calculate", ARGS)),
    tool_response(fragment(0, "a", "calculate", ARGS), fragment(1, "a", "calculate", ARGS)),
    b"data: {bad json}\n\n" + DONE,
])
async def test_invalid_stream_never_dispatches_partial_batch(backend, payload):
    provider, requests, responses = backend
    responses.append(payload)
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()))
    delivered = []
    with pytest.raises(ChatStreamError):
        async for item in loop.run(USER):
            delivered.append(item)
    assert not delivered and len(requests) == 1


async def test_transport_error_after_finish_never_dispatches(backend):
    class Broken(Chunks):
        async def __aiter__(self):
            yield sse({"tool_calls": [fragment(0, "a", "calculate", ARGS)]}, "tool_calls")
            raise httpx.ReadError("connection dropped")

    provider, _, responses = backend
    broken = Broken(b"")
    responses.append(broken)
    with pytest.raises(httpx.ReadError):
        await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())))
    assert broken.closed and not provider.llm_slots.locked()


async def test_cancel_during_sse_releases_slot_without_execution(backend):
    waiting = asyncio.Event()

    class Pending(Chunks):
        async def __aiter__(self):
            yield sse({"tool_calls": [fragment(0, "a", "calculate", ARGS)]})
            waiting.set()
            await asyncio.Event().wait()

    provider, requests, responses = backend
    stream = Pending(b"")
    responses.append(stream)
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()))
    task = asyncio.create_task(collect(loop))
    await asyncio.wait_for(waiting.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed and not provider.llm_slots.locked() and len(requests) == 1


async def test_invalid_arguments_can_be_corrected_in_next_round(backend):
    provider, requests, responses = backend
    responses.extend([tool_response(fragment(0, "bad", "calculate", '{"a":7,"operator":"/","b":0}')),
                      tool_response(fragment(0, "fixed", "calculate", ARGS)), answer()])
    events = await collect(AgentLoop(provider.chat_events, ToolExecutor(build_registry())))
    assert events[1].error.code == "invalid_arguments"
    assert events[3].result == {"value": 42}
    assert json.loads(requests[1]["messages"][-1]["content"])["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("code", ["execution_error", "timeout"])
async def test_tool_error_fed_back_then_retried(backend, code):
    provider, requests, responses = backend
    registry = build_registry()

    async def fail():
        if code == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("private error")

    registry.register(ToolSchema("fail", "test", {"type": "object"}), fail)
    responses.extend([tool_response(fragment(0, "bad", "fail", "{}")),
                      tool_response(fragment(0, "ok", "calculate", ARGS)), answer()])
    events = await collect(AgentLoop(provider.chat_events, ToolExecutor(registry, timeout_seconds=0.02)))
    assert events[1].error.code == code and events[3].ok
    result = json.loads(requests[1]["messages"][-1]["content"])
    assert not result["ok"] and result["error"]["code"] == code
    assert "private error" not in str(result)


@pytest.mark.parametrize(("limits", "code"), [({"max_rounds": 2}, "round_limit"),
                                                ({"max_total_tokens": 12}, "token_limit")])
async def test_limits_stop_before_orphan_tool(backend, limits, code):
    provider, requests, responses = backend
    responses.extend([tool_response(fragment(0, "a", "calculate", ARGS)),
                      tool_response(fragment(0, "b", "calculate", ARGS))])
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()), **limits)
    events = []
    with pytest.raises(AgentLoopError) as error:
        async for event in loop.run(USER):
            events.append(event)
    assert error.value.code == code
    assert len(requests) == (2 if code == "round_limit" else 1)
    assert len(events) == (2 if code == "round_limit" else 0)


async def test_expired_deadline_between_events_prevents_execution(backend):
    provider, _, responses = backend
    responses.append(tool_response(fragment(0, "a", "calculate", ARGS)))
    loop = AgentLoop(provider.chat_events, ToolExecutor(build_registry()), total_timeout=0.1)
    async with aclosing(loop.run(USER)) as stream:
        assert isinstance(await anext(stream), ToolCallEvent)
        await asyncio.sleep(0.12)
        with pytest.raises(TimeoutError):
            await anext(stream)


@pytest.mark.parametrize("cancel", [True, False])
async def test_cancellation_or_total_timeout_cleans_up_tool(backend, cancel):
    provider, requests, responses = backend
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def slow():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    registry = ToolRegistry()
    registry.register(ToolSchema("slow", "test", {"type": "object"}), slow)
    responses.append(tool_response(fragment(0, "a", "slow", "{}")))
    loop = AgentLoop(provider.chat_events, ToolExecutor(registry), total_timeout=3 if cancel else 0.1)
    task = asyncio.create_task(collect(loop))
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await task
    assert cleaned.is_set() and len(requests) == 1
