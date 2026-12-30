import asyncio
import json
import math
import time
from array import array
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

import httpx

from .config import DEFAULT_LLM_MODEL, INPUT_HZ, OUTPUT_HZ, Settings
from .edge_speech import edge_pcm
from .metrics import Metrics
from .streaming_asr import Paraformer, StreamingASR
from .turn import energy

if TYPE_CHECKING:
    from agent.events import ChatEvent

PCM_PACKET_BYTES = OUTPUT_HZ * 2 * 60 // 1000


class Providers(Protocol):
    def vad(self) -> Callable[[bytes], float]: ...
    def open_asr(self) -> StreamingASR | None: ...
    async def transcribe(self, pcm: bytes, *, partial: bool) -> str: ...
    def chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...
    def chat_events(self, messages: list[dict], *, tools, tool_choice, max_tokens) -> AsyncIterator["ChatEvent"]: ...
    def speech(self, text: str) -> AsyncIterator[bytes]: ...
    async def close(self): ...


class Demo:
    def vad(self):
        return lambda pcm: min(1, energy(pcm) * 14)

    def open_asr(self):
        return None

    async def transcribe(self, pcm: bytes, *, partial: bool):
        await asyncio.sleep(0.035 if partial else 0.075)
        # Synthetic high amplitude input exercises the short interruption path.
        if energy(pcm) > 0.28:
            return "等一下"
        return "这是一次演示语音输入。"

    async def chat(self, messages):
        for delta in ("语音输入已接收。", "这是无需模型的演示回复，", "音频会用提示音展示播放进度。"):
            await asyncio.sleep(0.045)
            yield delta

    async def chat_events(self, messages, *, tools, tool_choice, max_tokens):
        from agent.events import ChatFinishEvent, TextEvent

        async for text in self.chat(messages):
            yield TextEvent(text)
        yield ChatFinishEvent("stop")

    async def speech(self, text):
        count = min(20, len(text) + 2)
        for index in range(count):
            await asyncio.sleep(0.008)
            pcm = array("h", (round(4500 * math.sin(2 * math.pi * 440 * i / OUTPUT_HZ)
                                    * min(1, i / 200, (1440 - i) / 200))
                              for i in range(1440)))
            yield pcm.tobytes()

    async def close(self):
        pass


class Busy(RuntimeError):
    pass


class LLMHTTPError(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"LLM request failed with HTTP {status}")
        self.status = status
        self.code = {
            401: "llm_auth_failed",
            403: "llm_access_denied",
            429: "llm_rate_limited",
        }.get(status, "llm_http_failed")


async def _chat_data(provider, payload):
    cfg = provider.settings
    host = urlsplit(cfg.llm_url).hostname or ""
    if cfg.llm_model == DEFAULT_LLM_MODEL and (
        host in {"dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com"} or host.endswith(".maas.aliyuncs.com")
    ):
        payload["enable_thinking"] = False
        if payload.get("tools"):
            payload["tool_stream"] = True
    async with provider.llm_slots:
        async with provider.http.stream(
            "POST", cfg.llm_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": "Bearer " + cfg.llm_key}, json=payload,
        ) as stream:
            if not stream.is_success:
                raise LLMHTTPError(stream.status_code)
            pending = bytearray()
            event = bytearray()
            first_line = True
            async for chunk in stream.aiter_bytes():
                pending.extend(chunk)
                while (end := pending.find(b"\n")) >= 0:
                    if end > 16384:
                        raise ValueError("LLM event exceeds size limit")
                    line = bytes(pending[:end]).rstrip(b"\r")
                    del pending[:end + 1]
                    if first_line:
                        line = line.removeprefix(b"\xef\xbb\xbf")
                        first_line = False
                    if not line:
                        if event:
                            yield bytes(event[:-1])
                            event.clear()
                        continue
                    if line == b"data" or line.startswith(b"data:"):
                        event.extend(line[5:].removeprefix(b" "))
                        event.append(10)
                        if len(event) > 16385:
                            raise ValueError("LLM event exceeds size limit")
                if len(pending) > 16384:
                    raise ValueError("incomplete LLM event exceeds size limit")


class WhisperWorker:
    def __init__(self, transcribe, metrics: Metrics):
        self.transcribe = transcribe
        self.metrics = metrics
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper")
        self.available = asyncio.Semaphore(1)
        self.waiting_finals = 0
        self.jobs = set()

    async def run(self, pcm, partial):
        if partial and (self.available.locked() or self.waiting_finals):
            self.metrics.count("asr_partial_skipped")
            return ""
        start = time.monotonic()
        self.waiting_finals += int(not partial)
        try:
            async with asyncio.timeout(2):
                await self.available.acquire()
        except TimeoutError as error:
            raise Busy("ASR queue timeout") from error
        finally:
            self.waiting_finals -= int(not partial)
        self.metrics.observe("asr_queue", (time.monotonic() - start) * 1000)
        started = time.monotonic()
        try:
            future = asyncio.get_running_loop().run_in_executor(self.executor, self.transcribe, pcm)
        except RuntimeError:
            self.available.release()
            raise
        self.jobs.add(future)

        def release(done):
            self.jobs.discard(done)
            self.available.release()
            self.metrics.observe("asr_compute", (time.monotonic() - started) * 1000)
            if not done.cancelled():
                done.exception()

        future.add_done_callback(release)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if not future.done():
                self.metrics.count("asr_abandoned_compute")
            raise

    async def close(self):
        await asyncio.gather(*self.jobs, return_exceptions=True)
        self.executor.shutdown(wait=False)


class Real:
    def __init__(self, settings: Settings, metrics: Metrics):
        self.settings = settings
        self.metrics = metrics
        self.paraformer = None
        self.whisper = None
        if settings.asr_provider == "paraformer":
            self.paraformer = Paraformer(settings.paraformer_model, settings.paraformer_device, metrics)
        else:
            self.whisper = self.load_whisper(settings, metrics)
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(10, connect=4),
                                      limits=httpx.Limits(max_connections=8, max_keepalive_connections=4))
        self.llm_slots = asyncio.Semaphore(3)
        self.tts_slots = asyncio.Semaphore(3)
        self.music = None
        if settings.agent_enabled and settings.music_service_url:
            from agent.music import MusicClient

            self.music = MusicClient(settings.music_service_url)

    @staticmethod
    def load_whisper(settings: Settings, metrics: Metrics):
        import numpy as np
        from faster_whisper import WhisperModel

        path = Path(settings.whisper_model)
        if not path.is_dir():
            raise ValueError("WHISPER_MODEL must point to a local faster-whisper model directory")
        model = WhisperModel(str(path.resolve()), device=settings.whisper_device,
                             compute_type=settings.whisper_compute, local_files_only=True)

        def decode(pcm):
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            segments, _ = model.transcribe(audio, language=settings.whisper_language,
                                           beam_size=1, vad_filter=False, condition_on_previous_text=False)
            return "".join(segment.text for segment in segments).strip()

        return WhisperWorker(decode, metrics)

    def vad(self):
        if self.settings.vad_mode == "energy":
            return Demo().vad()
        return silero()

    async def transcribe(self, pcm, *, partial):
        if self.whisper is None:
            raise RuntimeError("Paraformer requires a streaming ASR session")
        return await self.whisper.run(pcm, partial)

    def open_asr(self):
        return self.paraformer.open_stream() if self.paraformer is not None else None

    async def chat(self, messages):
        system = {"role": "system", "content": "你是实时语音助手。用自然简短的中文回答，通常两三句话以内。"}
        payload = {"model": self.settings.llm_model, "messages": [system, *messages],
                   "stream": True, "max_tokens": 256}
        async with aclosing(_chat_data(self, payload)) as data:
            async for value in data:
                if value == b"[DONE]":
                    return
                choices = json.loads(value).get("choices") or []
                if choices and (delta := choices[0].get("delta", {}).get("content")):
                    yield delta
        raise ValueError("SSE ended before [DONE]")

    async def chat_events(self, messages: list[dict], *, tools: list[dict] | None = None,
                          tool_choice: str | dict | None = None, max_tokens: int = 256) -> AsyncIterator["ChatEvent"]:
        """Stream one completion from the supplied context, including its terminal metadata."""
        from .chat_stream import parse_chat_events

        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        payload = {"model": self.settings.llm_model, "messages": messages, "stream": True,
                   "stream_options": {"include_usage": True}, "max_tokens": max_tokens}
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        async with aclosing(_chat_data(self, payload)) as data:
            async with aclosing(parse_chat_events(data)) as events:
                async for event in events:
                    yield event

    async def speech(self, text):
        cfg = self.settings
        started = time.perf_counter()
        async with self.tts_slots:
            self.metrics.observe("tts_slot_wait", (time.perf_counter() - started) * 1000)
            if cfg.tts_provider == "edge":
                async with aclosing(edge_pcm(text, cfg.edge_voice, settings=cfg, metrics=self.metrics)) as audio:
                    async for chunk in audio:
                        yield chunk
                return
            async with self.http.stream(
                "POST", cfg.tts_url.rstrip("/") + "/audio/speech",
                headers={"Authorization": "Bearer " + cfg.tts_key},
                json={"model": cfg.tts_model, "voice": cfg.tts_voice, "input": text, "response_format": "pcm"},
            ) as stream:
                stream.raise_for_status()
                async for chunk in stream.aiter_bytes(PCM_PACKET_BYTES):
                    if len(chunk) % 2:
                        raise ValueError("partial PCM sample")
                    yield chunk

    async def close(self):
        if self.music is not None:
            await self.music.close()
        await self.http.aclose()
        if self.paraformer is not None:
            await self.paraformer.close()
        elif self.whisper is not None:
            await self.whisper.close()


def silero():
    import numpy as np
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad(onnx=True)

    def score(frame):
        audio = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768
        return float(model(torch.from_numpy(audio), INPUT_HZ).item())

    return score
