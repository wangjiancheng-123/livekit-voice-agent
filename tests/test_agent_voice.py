import asyncio
import json
import time
from collections import deque

import httpx
import pytest

from agent import ChatFinishEvent, TextEvent, ToolCallEvent, ToolSchema
from voice.config import FRAME_BYTES, Settings
from voice.metrics import Metrics
from voice.protocol import Command
from voice.providers import Demo, Real
from voice.runtime import Connection, Response
from voice.store import MemoryStore

FRAME = b"\x10\x00" * (FRAME_BYTES // 2)
CALC = ToolCallEvent("calc-1", "calculate", '{"a":7,"operator":"*","b":6}')
END = ChatFinishEvent("stop", 10)
TOOLS = ChatFinishEvent("tool_calls", 10)


class SpeechProvider(Demo):
    def __init__(self, *rounds):
        self.rounds = deque(rounds)
        self.contexts = []
        self.spoken = []
        self.llm_started = asyncio.Event()
        self.llm_closed = asyncio.Event()
        self.tts_started = asyncio.Event()
        self.tts_closed = asyncio.Event()
        self.release_llm = asyncio.Event()
        self.release_tts = asyncio.Event()
        self.release_llm.set()
        self.release_tts.set()
        self.interruption = "等一下"

    def vad(self):
        return lambda frame: float(frame == FRAME)

    async def transcribe(self, pcm, *, partial):
        return self.interruption

    async def chat_events(self, messages, **kwargs):
        self.contexts.append(list(messages))
        self.llm_started.set()
        try:
            for event in self.rounds.popleft():
                await self.release_llm.wait()
                if isinstance(event, Exception):
                    raise event
                yield event
        finally:
            self.llm_closed.set()

    async def speech(self, text):
        self.spoken.append(text)
        self.tts_started.set()
        try:
            await self.release_tts.wait()
            yield bytes(2880)
        finally:
            self.tts_closed.set()


def connect(provider, session=None, *, agent_enabled=True):
    session = session or MemoryStore(60, 4).create()[0]
    session.version += 1
    events = asyncio.Queue()

    async def send(packet):
        size = int.from_bytes(packet[:2], "big")
        events.put_nowait(json.loads(packet[2:2 + size]))

    cfg = Settings(agent_enabled=agent_enabled, eot_fixed=128)
    core = Connection(cfg, session, provider, Metrics(), send)
    core.start()
    core.control(Command("hello"))
    return core, events


async def expect(events, kind):
    async with asyncio.timeout(2):
        while True:
            event = await events.get()
            if event["type"] == kind:
                return event


def reply(core, question="帮我算一下"):
    turn = core.session.add_turn(question)
    core.session.response_index += 1
    resp = core.response = Response(core.session.response_index, turn, "trace", time.monotonic())
    resp.task = core.spawn(core.reply(resp))
    return resp


async def finish(core, events, resp):
    end = await expect(events, "tts_end")
    assert end["response_id"] == resp.id
    core.control(Command("playback_end", resp.id, end["samples"]))
    await expect(events, "response_done")
    await resp.task


async def interrupt(core, events):
    for _ in range(9):
        core.add_frame(FRAME)
    event = await expect(events, "stop_audio")
    assert event["reason"] == "barge_in"


@pytest.mark.parametrize("enabled", [False, True])
async def test_normal_voice_streams_before_model_finishes(enabled):
    class Streaming(SpeechProvider):
        async def chat(self, messages):
            yield "你好，欢迎参加2026年的活动。"
            await self.release_llm.wait()
            yield "今天想聊什么？"

        async def chat_events(self, messages, **kwargs):
            async for text in self.chat(messages):
                yield TextEvent(text)
            yield END

    provider = Streaming()
    provider.release_llm.clear()
    core, events = connect(provider, agent_enabled=enabled)
    try:
        await expect(events, "session_ready")
        resp = reply(core, "你好")
        await expect(events, "tts_audio")
        assert provider.spoken == ["你好，欢迎参加2026年的活动。"]
        assert resp.turn.heard == ""
        provider.release_llm.set()
        await finish(core, events, resp)
        assert resp.turn.heard == "你好，欢迎参加2026年的活动。今天想聊什么？"
    finally:
        await core.close()


@pytest.mark.parametrize("multi", [False, True])
async def test_tools_private_context_and_played_text_only(multi):
    rounds = [[TextEvent("我来算一下。"), CALC, TOOLS]]
    if multi:
        rounds.append([ToolCallEvent("calc-2", "calculate", '{"a":42,"operator":"+","b":5}'), TOOLS])
    answer = "结果是47。" if multi else "结果是42。"
    provider = SpeechProvider(*rounds, [TextEvent(answer), END])
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        resp = reply(core)
        await expect(events, "tts_end")
        assert provider.spoken == ["我来算一下。", answer]
        assert resp.turn.heard == ""
        core.control(Command("playback_progress", resp.id, 1439))
        assert not resp.turn.heard
        core.control(Command("playback_progress", resp.id, 1440))
        assert resp.turn.heard == "我来算一下。"
        core.control(Command("playback_end", resp.id, resp.sent))
        await expect(events, "response_done")
        assert core.session.messages() == [{"role": "user", "content": "帮我算一下"},
                                           {"role": "assistant", "content": "我来算一下。" + answer}]
        assert [m["role"] for m in provider.contexts[-1]].count("system") == 1
        assert [m["role"] for m in provider.contexts[-1]].count("tool") == (2 if multi else 1)
        assert core.metrics.counters["agent_transition_committed"] == 1
        assert core.metrics.samples["transition_to_first_playback_ack"]
        assert core.metrics.samples["transition_tts_first_pcm"]
    finally:
        await core.close()


@pytest.mark.parametrize("error", ["execution_error", "timeout"])
async def test_tool_failure_does_not_speak_false_success(error):
    async def fail():
        if error == "timeout":
            await asyncio.Event().wait()
        raise RuntimeError("private detail")

    provider = SpeechProvider([TextEvent("已经帮你"), TextEvent("算好了。"),
                              ToolCallEvent("bad", "fail", "{}"), TOOLS],
                              [TextEvent("结果是42。"), END])
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        executor = core.agent_loop.executor
        executor.timeout_seconds = 0.02
        executor.registry.register(ToolSchema("fail", "test", {"type": "object"}), fail)
        resp = reply(core)
        await finish(core, events, resp)
        assert json.loads(provider.contexts[-1][-1]["content"])["error"]["code"] == error
        assert provider.spoken == ["这次工具调用没有成功，请稍后再试。"]
        assert resp.turn.heard == provider.spoken[0]
    finally:
        await core.close()


async def test_barge_in_cancels_stream_and_tts():
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            packet = {"choices": [{"index": 0, "delta": {"content": "我先说第一句。"}}]}
            yield b"data: " + json.dumps(packet).encode() + b"\n\n"
            await asyncio.Event().wait()

        async def aclose(self):
            provider.llm_closed.set()

    provider = SpeechProvider()
    provider.chat_events = Real.chat_events.__get__(provider)
    provider.settings = Settings(llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)
    provider.http = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, stream=Stream())))
    provider.release_tts.clear()
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        resp = reply(core)
        await asyncio.wait_for(provider.tts_started.wait(), 1)
        await interrupt(core, events)
        await asyncio.gather(resp.task, return_exceptions=True)
        assert provider.llm_closed.is_set() and provider.tts_closed.is_set()
        assert not provider.llm_slots.locked()
        assert not resp.turn.heard and not resp.sent
    finally:
        await core.close()
        await provider.http.aclose()


async def test_barge_in_during_tool_before_first_audio_and_late_result():
    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def late():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
            return {"value": "late"}

    provider = SpeechProvider([ToolCallEvent("slow", "late", "{}"), TOOLS], [TextEvent("新的回答。"), END])
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        core.agent_loop.executor.registry.register(ToolSchema("late", "test", {"type": "object"}), late)
        first = reply(core)
        await asyncio.wait_for(started.wait(), 1)
        assert first.sent == 0
        await interrupt(core, events)
        await asyncio.wait_for(cancelled.wait(), 1)
        for _ in range(4):
            core.add_frame(bytes(FRAME_BYTES))
        start = await expect(events, "response_start")
        if start["response_id"] == first.id:
            start = await expect(events, "response_start")
        second = core.response
        assert second.id == start["response_id"] and second.id != first.id
        release.set()
        await asyncio.gather(first.task, return_exceptions=True)
        await finish(core, events, second)
        assert not first.turn.heard and second.turn.heard == "新的回答。"
        assert len(provider.contexts) == 2 and provider.spoken == ["新的回答。"]
        assert all(m["role"] != "tool" for m in provider.contexts[-1])
    finally:
        release.set()
        await core.close()


async def test_barge_in_after_tool_before_first_tts_packet():
    provider = SpeechProvider([CALC, TOOLS], [TextEvent("结果是42。"), END])
    provider.release_tts.clear()
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        resp = reply(core)
        await asyncio.wait_for(provider.tts_started.wait(), 1)
        assert core.metrics.counters["agent_tool_success"] == 1 and resp.sent == 0
        await interrupt(core, events)
        await asyncio.gather(resp.task, return_exceptions=True)
        assert provider.tts_closed.is_set() and not resp.turn.heard
        assert all(m["role"] != "tool" for m in core.session.messages())
    finally:
        await core.close()


async def test_backchannel_pauses_and_resumes_without_cancelling_agent():
    class WaitingAnswer(SpeechProvider):
        async def chat_events(self, messages, **kwargs):
            if messages[-1]["role"] == "tool":
                await self.release_llm.wait()
            for event in self.rounds.popleft():
                yield event

    provider = WaitingAnswer([TextEvent("我来算一下。"), CALC, TOOLS], [TextEvent("答案是42。"), END])
    provider.release_llm.clear()
    provider.interruption = "嗯嗯"
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        resp = reply(core)
        await expect(events, "tts_audio")
        for frame in [FRAME] * 9 + [bytes(FRAME_BYTES)] * 4:
            core.add_frame(frame)
        await expect(events, "pause_audio")
        await expect(events, "resume_audio")
        assert core.response is resp and not resp.task.cancelled()
        provider.release_llm.set()
        await finish(core, events, resp)
        assert resp.turn.heard == "我来算一下。答案是42。"
    finally:
        await core.close()


async def test_disconnect_and_resume_drops_unplayed_text_and_private_tool_messages():
    provider = SpeechProvider([TextEvent("我来算一下。"), CALC, TOOLS], [TextEvent("结果是42。"), END])
    core, events = connect(provider)
    await expect(events, "session_ready")
    resp = reply(core)
    await expect(events, "tts_end")
    core.control(Command("playback_progress", resp.id, 1440))
    await core.close()
    renewed, events = connect(SpeechProvider(), core.session)
    try:
        event = await expect(events, "session_ready")
        assert event["resumed"] and event["history"] == [
            {"role": "user", "content": "帮我算一下"}, {"role": "assistant", "content": "我来算一下。"}]
        core.control(Command("playback_end", resp.id, resp.sent))
        assert resp.turn.heard == "我来算一下。"
    finally:
        await renewed.close()


async def test_stream_failure_does_not_commit_orphan_tool_messages():
    provider = SpeechProvider([CALC, TOOLS], [RuntimeError("truncated")])
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        resp = reply(core)
        assert (await expect(events, "error"))["code"] == "reply_failed"
        assert core.response is None and not resp.turn.heard
        assert core.session.messages() == [{"role": "user", "content": "帮我算一下"}]
    finally:
        await core.close()
