from array import array
from dataclasses import replace

import av
import pytest

from voice import edge_speech
from voice.config import Settings


@pytest.mark.asyncio
async def test_edge_mp3_packets_decode_to_playable_pcm(monkeypatch):
    encoder = av.CodecContext.create("libmp3lame", "w")
    encoder.sample_rate = 24000
    encoder.layout = "mono"
    encoder.format = "s16p"
    frame = av.AudioFrame(format="s16p", layout="mono", samples=1152)
    frame.sample_rate = 24000
    frame.planes[0].update((array("h", [3500, 2000, -2000, -3500]) * 288).tobytes())
    compressed = b"".join(bytes(packet) for packet in encoder.encode(frame) + encoder.encode(None))

    class FakeCommunicate:
        def __init__(self, text, voice):
            assert text == "测试"
            assert voice == "zh-CN-XiaoxiaoNeural"

        async def stream(self):
            yield {"type": "SentenceBoundary"}
            for start in range(0, len(compressed), 37):
                yield {"type": "audio", "data": compressed[start:start + 37]}

    monkeypatch.setattr(edge_speech.edge_tts, "Communicate", FakeCommunicate)
    result = [chunk async for chunk in edge_speech.edge_pcm("测试", Settings().edge_voice)]
    assert result and all(0 < len(chunk) <= 2880 and len(chunk) % 2 == 0 for chunk in result)
    assert max(map(abs, array("h", b"".join(result)))) > 500


def test_edge_does_not_require_a_tts_key(tmp_path):
    config = replace(Settings(), mode="real", whisper_model=str(tmp_path), llm_key="test-only")
    assert config.tts_provider == "edge"
    with pytest.raises(ValueError, match="TTS_API_KEY"):
        replace(config, tts_provider="openai")
