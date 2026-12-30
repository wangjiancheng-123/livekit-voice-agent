import asyncio
from array import array
from contextlib import aclosing
from dataclasses import replace

import av
import pytest

from voice import edge_speech
from voice.config import Settings
from voice.metrics import Metrics
from voice.providers import Real


@pytest.fixture
def mp3():
    encoder = av.CodecContext.create("libmp3lame", "w")
    encoder.sample_rate = 24000
    encoder.layout = "mono"
    encoder.format = "s16p"
    frame = av.AudioFrame(format="s16p", layout="mono", samples=1152)
    frame.sample_rate = 24000
    frame.planes[0].update((array("h", [3500, 2000, -2000, -3500]) * 288).tobytes())
    return b"".join(bytes(packet) for packet in encoder.encode(frame) + encoder.encode(None))


async def test_edge_mp3_packets_decode_to_playable_pcm(monkeypatch, mp3):
    class FakeCommunicate:
        def __init__(self, text, voice, **kwargs):
            assert text == "测试"
            assert voice == "zh-CN-XiaoxiaoNeural"

        async def stream(self):
            yield {"type": "SentenceBoundary"}
            for start in range(0, len(mp3), 37):
                yield {"type": "audio", "data": mp3[start:start + 37]}

    monkeypatch.setattr(edge_speech.edge_tts, "Communicate", FakeCommunicate)
    result = [chunk async for chunk in edge_speech.edge_pcm("测试", Settings().edge_voice)]
    assert result and all(0 < len(chunk) <= 2880 and len(chunk) % 2 == 0 for chunk in result)
    assert max(map(abs, array("h", b"".join(result)))) > 500


@pytest.mark.parametrize("phase", ["connect", "first_packet", "idle"])
async def test_phase_deadlines_close_stream(monkeypatch, phase):
    settings = replace(Settings(), **{"tts_" + phase + "_timeout": 0.02})
    metrics = Metrics()
    closed = asyncio.Event()

    class Stream:
        def __init__(self, text, voice, *, connector, **kwargs):
            self.connector = connector

        async def stream(self):
            try:
                if phase != "connect":
                    await self.connector.connect()
                if phase == "idle":
                    yield {"type": "audio", "data": b"mp3"}
                yield {"type": "SentenceBoundary"}
                await asyncio.Event().wait()
            finally:
                closed.set()

    async def connect(*args, **kwargs):
        return None

    monkeypatch.setattr(edge_speech.aiohttp.TCPConnector, "connect", connect)
    monkeypatch.setattr(edge_speech.edge_tts, "Communicate", Stream)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            async for _ in edge_speech.edge_audio("test", "voice", settings, metrics):
                pass
    assert closed.is_set() and metrics.counters["tts_failure_" + phase] == 1
    assert metrics.samples["tts_" + phase]


@pytest.mark.parametrize("mode", ["retry", "exhausted", "partial"])
async def test_retry_budget_and_no_replay_after_pcm(monkeypatch, mp3, mode, caplog):
    attempts = []
    metrics = Metrics()
    settings = replace(Settings(), tts_retry_budget=0.01 if mode == "exhausted" else 20)
    failure = edge_speech.edge_tts.exceptions.ConnectionClosedBeforeAudio("private-request")

    class Stream:
        def __init__(self, text, voice, **kwargs):
            assert kwargs["max_retries"] == 0
            attempts.append(self)

        async def stream(self):
            if mode == "partial" or len(attempts) > 1:
                yield {"type": "audio", "data": mp3}
            if len(attempts) == 1:
                raise failure

    monkeypatch.setattr(edge_speech.edge_tts, "Communicate", Stream)
    async with aclosing(edge_speech.edge_pcm("test", "voice", settings=settings, metrics=metrics)) as audio:
        if mode == "retry":
            assert [chunk async for chunk in audio]
            assert len(attempts) == 2 and metrics.counters["tts_retry"] == 1
            assert metrics.samples["tts_retry_backoff"]
        else:
            if mode == "partial":
                assert await anext(audio)
            with pytest.raises(type(failure)) as error:
                async for _ in audio:
                    pass
            assert error.value is failure and len(attempts) == 1
            assert metrics.counters["tts_retry_budget_exhausted"] == int(mode == "exhausted")
    assert "ConnectionClosedBeforeAudio" in caplog.text and "private-request" not in caplog.text


async def test_retry_budget_includes_prior_attempt_and_backoff(monkeypatch):
    metrics = Metrics()
    attempts = []

    class Stream:
        def __init__(self, text, voice, **kwargs):
            attempts.append(self)

        async def stream(self):
            if len(attempts) == 1:
                raise edge_speech.edge_tts.exceptions.ConnectionClosedBeforeAudio("closed")
            await asyncio.Event().wait()
            yield {}

    monkeypatch.setattr(edge_speech.edge_tts, "Communicate", Stream)
    settings = replace(Settings(), tts_retry_budget=1.2)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(2):
            async for _ in edge_speech.edge_audio("test", "voice", settings, metrics):
                pass
    assert len(attempts) == 2 and metrics.counters["tts_failure_retry_budget"] == 1
    assert metrics.counters["tts_retry"] == 1


def test_edge_does_not_require_a_tts_key(tmp_path):
    config = replace(Settings(), mode="real", whisper_model=str(tmp_path), llm_key="test-only")
    assert config.tts_provider == "edge"
    with pytest.raises(ValueError, match="TTS_API_KEY"):
        replace(config, tts_provider="openai")


async def test_real_provider_passes_service_metrics_to_edge(monkeypatch):
    metrics = Metrics()
    monkeypatch.setattr(Real, "load_whisper", staticmethod(lambda settings, metrics: None))

    async def speech(text, voice, **options):
        assert options["metrics"] is metrics
        yield bytes(2880)

    monkeypatch.setattr("voice.providers.edge_pcm", speech)
    provider = Real(Settings(), metrics)
    try:
        assert [part async for part in provider.speech("test")] == [bytes(2880)]
        assert metrics.samples["tts_slot_wait"]
    finally:
        await provider.close()
