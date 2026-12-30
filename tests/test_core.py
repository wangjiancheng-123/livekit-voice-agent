import asyncio
import json
from dataclasses import replace

import pytest
from httpx import AsyncClient, MockTransport, Response as HTTPResponse

from voice.config import FRAME_BYTES, Settings
from voice.metrics import Metrics
from voice.protocol import Command, decode_control, encode
from voice.providers import Demo, Real, WhisperWorker
from voice.runtime import Connection, Response
from voice.store import MemoryStore
from voice.turn import Framer, TextCommit, TurnDetector, Utterance, interrupt_intent

FRAME = b"\x10\x00" * (FRAME_BYTES // 2)


def test_framing_and_onset_preroll():
    framer = Framer()
    raw = bytes(range(256)) * 12
    assert framer.feed(raw[:517]) == []
    assert framer.feed(raw[517:1131]) == [raw[:1024]]
    assert framer.feed(raw[1131:]) == [raw[1024:2048], raw[2048:3072]]
    vad = TurnDetector(Settings())
    for n in range(13):
        frame = n.to_bytes(2, "little") * 512
        event, item = vad.feed(frame, float(n >= 10), n * 0.032, False)
    assert event == "speech_start"
    assert [int.from_bytes(frame[:2], "little") for frame in item.frames] == list(range(3, 13))


def test_eot_clamps_and_learns_only_in_turn():
    detector = TurnDetector(Settings())
    for n in range(20):
        detector.feed(FRAME, 0, n, False)
    assert detector.pause_ema == 0
    for n in range(13):
        detector.feed(FRAME, 1, n, False)
    item = detector.current
    item.partial = "因为"
    unfinished = detector.threshold(item)
    item.partial = "你知道答案吗？"
    assert 320 <= detector.threshold(item) < unfinished <= 1200
    for n in range(4):
        detector.feed(FRAME, 0, n, False)
    assert detector.pause_ema == 0
    detector.feed(FRAME, 1, 5, False)
    assert detector.pause_ema > 0
    pause_ema = detector.pause_ema
    for n in range(40):
        detector.feed(FRAME, 0, n, False)
    assert detector.current is None and detector.pause_ema == pause_ema


@pytest.mark.asyncio
async def test_hybrid_endpoint_discards_predictions_after_speech_resumes(monkeypatch):
    import threading

    pytest.importorskip("livekit.local_inference")
    started = threading.Event()
    release = threading.Event()

    def predict(pcm, samples):
        started.set()
        release.wait(2)
        return 0.99

    monkeypatch.setattr("voice.endpoint.predict", predict)
    core, events = make_core(BlockingFinal(), eot_mode="hybrid")
    try:
        core.start()
        core.control(Command("hello"))
        await expect(events, "session_ready")
        for frame in [FRAME] * 6 + [bytes(FRAME_BYTES)] * 7:
            core.add_frame(frame)
        assert await asyncio.to_thread(started.wait, 2)
        item = core.detector.current
        prediction = core.endpoint.task
        core.add_frame(FRAME)
        await asyncio.wait_for(asyncio.gather(prediction, return_exceptions=True), 2)
        assert prediction.cancelled() and item.end_probability is None
        item.end_probability, item.end_threshold = 0.1, 0.29
        assert core.detector.threshold(item) == core.cfg.eot_max
        item.end_probability = 0.95
        assert core.detector.threshold(item) == core.cfg.eot_min
        item.partial = "因为"
        assert core.detector.threshold(item) > core.cfg.eot_min
    finally:
        release.set()
        await core.close()


@pytest.mark.asyncio
async def test_track_pause_resume_and_cancel_discards_unplayed_segment():
    class TrackOutput:
        def __init__(self):
            self.frames = asyncio.Queue()
            self.cleared = False

        async def capture_frame(self, frame):
            self.frames.put_nowait(frame)

        async def wait_for_playout(self):
            await asyncio.Event().wait()

        def clear_queue(self):
            self.cleared = True

    core, events = make_core(playback_mode="webrtc")
    core.audio_output = TrackOutput()
    turn = core.session.add_turn("测试")
    resp = core.response = Response(1, turn, "trace", 0)
    queue = asyncio.Queue()
    queue.put_nowait(("这是要播放的内容。", 0))
    resp.task = core.spawn(core.synthesize(resp, queue))
    try:
        await asyncio.wait_for(core.audio_output.frames.get(), 2)
        await core.pause(Utterance(1, 0, True, [], 4), resp)
        await expect(events, "pause_audio")
        await asyncio.sleep(0.04)
        assert core.audio_output.frames.empty()
        core.control(Command("playback_progress", 1, resp.sent))
        assert resp.played == 0
        await core.resume(resp)
        await asyncio.wait_for(core.audio_output.frames.get(), 2)
        await core.stop_response("barge_in")
        assert core.audio_output.cleared and not turn.heard
        await expect(events, "stop_audio")
    finally:
        await core.close()


def test_tts_boundaries_leave_decimal_date_and_url_intact():
    splitter = TextCommit()
    assert not list(splitter.feed("预计费用是123"))
    assert not list(splitter.feed(".56元，日期是2026/12"))
    assert list(splitter.feed("/12，链接是https://example")) == ["预计费用是123.56元，日期是2026/12/12，"]
    assert list(splitter.feed(".com。下一个项目")) == ["链接是https://example.com。"]
    assert list(splitter.feed("", final=True)) == ["下一个项目"]
    assert not interrupt_intent("嗯嗯", 600, True, True)
    assert interrupt_intent("等一下", 128, False, False)
    assert interrupt_intent("嗯，我是要改时间", 440, True, True)


def test_store_ownership_ttl_and_complete_turn_budget():
    now = [50]
    store = MemoryStore(60, 5, clock=lambda: now[0])
    record, token = store.create()
    other, other_token = store.create()
    assert store.authenticate(record.id, token) is record
    with pytest.raises(PermissionError):
        store.authenticate(record.id, other_token)
    for _ in range(3):
        turn = record.add_turn("字" * 1300)
        turn.heard = "回复" * 400
        record.trim()
    assert len(record.turns) == 1
    assert not other.messages()
    now[0] += 61
    with pytest.raises(PermissionError):
        store.authenticate(record.id, token)


def test_protocol_version_and_payload_bound():
    raw = b'{"v":1,"type":"playback_end","connection_version":3,"response_id":1,"samples":40}'
    assert decode_control(raw, 3) == Command("playback_end", 1, 40)
    with pytest.raises(ValueError):
        decode_control(raw, 4)
    with pytest.raises(ValueError):
        decode_control(raw.replace(b"40", b"true"), 3)
    with pytest.raises(ValueError):
        encode({}, b"x" * 8192)


def make_core(provider=None, **settings):
    cfg = replace(Settings(), **settings)
    session, _ = MemoryStore(60, 5).create()
    session.version = 1
    events = asyncio.Queue()

    async def send(wire):
        import json

        size = int.from_bytes(wire[:2], "big")
        events.put_nowait(json.loads(wire[2:2 + size]))

    core = Connection(cfg, session, provider or Demo(), Metrics(), send)
    return core, events


async def expect(events, target, count=1):
    async with asyncio.timeout(3):
        while True:
            event = await events.get()
            if event["type"] == target:
                count -= 1
                if not count:
                    return event


class BlockingFinal(Demo):
    def __init__(self):
        self.can_finish = asyncio.Event()

    def vad(self):
        return lambda frame: float(frame == FRAME)

    async def transcribe(self, pcm, *, partial):
        if not partial:
            await self.can_finish.wait()
        return "想查询订单状态。"


@pytest.mark.asyncio
async def test_slow_final_does_not_block_ordered_ingest():
    provider = BlockingFinal()
    core, events = make_core(provider, eot_fixed=128)
    try:
        core.start()
        core.control(Command("hello"))
        await expect(events, "session_ready")
        for frame in [FRAME] * 6 + [bytes(FRAME_BYTES)] * 4 + [FRAME] * 6:
            core.add_frame(frame)
        assert (await expect(events, "speech_start", 2))["utterance_id"] == 2
        assert not core.session.turns
        provider.can_finish.set()
        assert (await expect(events, "asr_final"))["utterance_id"] == 1
    finally:
        await core.close()
    assert not core.tasks


@pytest.mark.asyncio
async def test_streaming_final_waits_for_partial_and_sends_only_remaining_frames():
    started = asyncio.Event()
    release = asyncio.Event()
    streams = []

    class Stream:
        chunk_frames = 15

        def __init__(self):
            self.chunks = []

        async def feed(self, pcm, *, final=False):
            self.chunks.append((pcm, final))
            if not final:
                started.set()
                await release.wait()
            return "查询订单"

    class Provider(BlockingFinal):
        def open_asr(self):
            stream = Stream()
            streams.append(stream)
            return stream

    core, events = make_core(Provider(), eot_fixed=128)
    silence = bytes(FRAME_BYTES)
    try:
        core.start()
        core.control(Command("hello"))
        await expect(events, "session_ready")
        for _ in range(16):
            core.add_frame(FRAME)
        await asyncio.wait_for(started.wait(), 3)
        for frame in [silence] * 4 + [FRAME] * 3:
            core.add_frame(frame)
        assert (await expect(events, "speech_start"))["utterance_id"] == 1
        assert (await expect(events, "speech_start"))["utterance_id"] == 2
        assert streams[0].chunks == [(FRAME * 15, False)]
        assert streams[1].chunks == []
        release.set()
        assert (await expect(events, "asr_final"))["utterance_id"] == 1
        assert streams[0].chunks == [(FRAME * 15, False), (FRAME + silence * 4, True)]
        for _ in range(4):
            core.add_frame(silence)
        assert (await expect(events, "asr_final"))["utterance_id"] == 2
        assert streams[1].chunks == [(FRAME * 3 + silence * 4, True)]
    finally:
        await core.close()


@pytest.mark.asyncio
async def test_stale_ack_and_fencing_leave_history_unchanged():
    core, events = make_core()
    turn = core.session.add_turn("用户问题")
    resp = core.response = Response(2, turn, "trace", 0, sent=400)
    resp.segments.append((200, "已播句。"))
    resp.segments.append((400, "后续句。"))
    core.control(Command("playback_progress", 1, 400))
    core.control(Command("playback_progress", 2, 199))
    assert not turn.heard
    core.control(Command("playback_progress", 2, 200))
    assert turn.heard == "已播句。"
    core.control(Command("playback_progress", 2, 198))
    core.control(Command("playback_progress", 2, 500))
    core.session.version += 1
    core.control(Command("playback_end", 2, 400))
    await core.emit("llm_delta", response=resp, guard=resp, text="stale")
    assert turn.heard == "已播句。" and events.empty()


@pytest.mark.asyncio
async def test_pause_resume_then_confirmed_cancel():
    core, events = make_core()
    turn = core.session.add_turn("输入")
    item = Utterance(1, 0, True, [], 4)
    try:
        resp = core.response = Response(1, turn, "trace", 0, sent=200)
        await core.pause(item, resp)
        await expect(events, "pause_audio")
        assert core.response is resp and resp.state == "paused"
        await expect(events, "resume_audio")
        assert core.response is resp and resp.state == "playing"
        await core.stop_response("barge_in")
        assert (await expect(events, "stop_audio"))["response_id"] == 1
        assert core.response is None
    finally:
        await core.close()


@pytest.mark.asyncio
async def test_acoustic_pause_and_short_confirmed_barge_in():
    class Interrupting(BlockingFinal):
        async def transcribe(self, pcm, *, partial):
            if not partial:
                await self.can_finish.wait()
            return "等一下"

    provider = Interrupting()
    core, events = make_core(provider, eot_fixed=128)
    turn = core.session.add_turn("原来的问题")
    core.session.response_index = 1
    core.response = Response(1, turn, "trace", 0, sent=4800)
    try:
        core.start()
        core.control(Command("hello"))
        await expect(events, "session_ready")
        for _ in range(9):
            core.add_frame(FRAME)
        assert (await expect(events, "pause_audio"))["response_id"] == 1
        assert (await expect(events, "stop_audio"))["reason"] == "barge_in"
        assert core.response is None and not turn.heard
        for _ in range(4):
            core.add_frame(bytes(FRAME_BYTES))
        assert (await expect(events, "speech_end"))["utterance_id"] == 1
        provider.can_finish.set()
        assert (await expect(events, "response_start"))["response_id"] == 2
        assert [item.user for item in core.session.turns] == ["原来的问题", "等一下"]
    finally:
        await core.close()


@pytest.mark.asyncio
async def test_default_qwen_streams_without_thinking():
    provider = Real.__new__(Real)
    provider.settings = replace(Settings(), llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)

    def reply(request):
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3.7-flash"
        assert payload["enable_thinking"] is False
        return HTTPResponse(
            200,
            content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        )

    async with AsyncClient(transport=MockTransport(reply)) as provider.http:
        answer = [part async for part in provider.chat([{"role": "user", "content": "test"}])]
    assert answer == ["ok"]


@pytest.mark.asyncio
async def test_classic_chat_rejects_unterminated_sse_and_releases_slot():
    provider = Real.__new__(Real)
    provider.settings = Settings(llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)
    transport = MockTransport(lambda request: HTTPResponse(
        200, content=b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'))
    async with AsyncClient(transport=transport) as provider.http:
        with pytest.raises(ValueError, match="SSE ended before"):
            async for _ in provider.chat([{"role": "user", "content": "test"}]):
                pass
        assert not provider.llm_slots.locked()


@pytest.mark.asyncio
async def test_llm_rate_limit_reports_provider_failure():
    class LimitedLLM(Demo):
        chat = Real.chat

    provider = LimitedLLM()
    provider.settings = replace(Settings(), llm_url="https://example.invalid/v1", llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)
    transport = MockTransport(lambda request: HTTPResponse(429, json={"error": {"code": "limit_requests"}}))
    async with AsyncClient(transport=transport) as provider.http:
        core, events = make_core(provider)
        try:
            turn = core.session.add_turn("输入")
            response = core.response = Response(1, turn, "trace", 0)
            await core.reply(response)
            assert (await expect(events, "error"))["code"] == "llm_rate_limited"
            assert core.metrics.counters["llm_rate_limited"] == 1
            assert not turn.heard
        finally:
            await core.close()


class BrokenTTS(Demo):
    def __init__(self):
        self.closed = False

    async def chat(self, messages):
        try:
            yield "这是第一段。"
            await asyncio.sleep(20)
        finally:
            self.closed = True

    async def speech(self, text):
        raise TimeoutError
        yield b""


@pytest.mark.asyncio
async def test_tts_failure_cancels_llm_and_history():
    provider = BrokenTTS()
    core, events = make_core(provider)
    try:
        turn = core.session.add_turn("输入")
        resp = core.response = Response(1, turn, "trace", 0)
        resp.task = core.spawn(core.reply(resp))
        assert (await expect(events, "error"))["code"] == "reply_failed"
        assert provider.closed and not turn.heard and core.response is None
    finally:
        await core.close()


@pytest.mark.asyncio
async def test_input_overflow_invalidates_connection():
    core, _ = make_core()
    core.ready = True
    for _ in range(26):
        core.add_frame(FRAME)
    assert not core.live()
    assert core.metrics.counters["input_overload"] == 1


@pytest.mark.asyncio
async def test_whisper_cancellation_retains_worker_lease():
    from threading import Event

    release = Event()
    started = Event()

    def decode(_):
        started.set()
        release.wait(2)
        return "done"

    worker = WhisperWorker(decode, Metrics())
    request = asyncio.create_task(worker.run(FRAME, partial=False))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert worker.available.locked()
        assert await worker.run(FRAME, partial=True) == ""
    finally:
        release.set()
        await worker.close()
    assert not worker.available.locked()
