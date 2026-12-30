import asyncio
import math
import time
from contextlib import aclosing

import aiohttp
import av
import edge_tts

from .config import Settings
from .metrics import Metrics

PCM_RATE = 24000
PCM_PACKET_BYTES = PCM_RATE * 2 * 60 // 1000
MAX_MP3_BYTES = 1024 * 1024


class EdgeConnector(aiohttp.TCPConnector):
    """Separate socket/TLS setup from the wait for the first audio event."""

    def __init__(self, settings, metrics, retry_deadline):
        super().__init__()
        self.settings = settings
        self.metrics = metrics
        self.retry_deadline = retry_deadline
        self.phase = "connect"
        self.budget_limited = False
        self.started = time.perf_counter()
        self.timer = None

    def start_phase(self, phase, seconds):
        self.phase = phase
        self.started = time.perf_counter()
        deadline = asyncio.get_running_loop().time() + seconds
        self.budget_limited = self.retry_deadline is not None and deadline > self.retry_deadline
        if self.budget_limited:
            deadline = self.retry_deadline
        self.timer.reschedule(deadline)

    def observe(self):
        self.metrics.observe("tts_" + self.phase, (time.perf_counter() - self.started) * 1000)

    async def connect(self, *args, **kwargs):
        if self.phase == "first_packet":
            # Edge may repeat its handshake internally after a clock-skew response.
            self.observe()
            self.start_phase("connect", self.settings.tts_connect_timeout)
        connection = await super().connect(*args, **kwargs)
        self.observe()
        # The public connector returns before the HTTP WebSocket upgrade.
        self.start_phase("first_packet", self.settings.tts_first_packet_timeout)
        return connection


async def edge_audio(text, voice, settings, metrics):
    """Retry only before any MP3 bytes have been exposed to the decoder."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.tts_retry_budget
    for attempt in range(3):
        if attempt and loop.time() >= deadline:
            metrics.tts_failure("retry_budget", TimeoutError())
            raise TimeoutError("Edge retry budget exhausted")
        received = False
        connector = EdgeConnector(settings, metrics, deadline if attempt else None)
        try:
            async with connector:
                communicate = edge_tts.Communicate(
                    text, voice, connector=connector, max_retries=0,
                    connect_timeout=math.ceil(settings.tts_connect_timeout),
                    receive_timeout=math.ceil(settings.tts_idle_timeout),
                )
                async with aclosing(communicate.stream()) as stream:
                    while True:
                        async with asyncio.timeout(None) as timer:
                            connector.timer = timer
                            if received:
                                connector.retry_deadline = None
                                connector.start_phase("idle", settings.tts_idle_timeout)
                            else:
                                connector.start_phase("connect", settings.tts_connect_timeout)
                            while True:
                                event = await anext(stream, None)
                                if event is None or event["type"] == "audio":
                                    break
                        connector.observe()
                        if event is None:
                            return
                        received = True
                        yield event["data"]
        except asyncio.CancelledError:
            connector.observe()
            raise
        except Exception as error:
            connector.observe()
            if connector.budget_limited and connector.timer.expired():
                metrics.tts_failure("retry_budget", error)
                metrics.count("tts_retry_budget_exhausted")
            else:
                metrics.tts_failure(connector.phase, error)
            if received or attempt == 2 or not isinstance(error, edge_tts.exceptions.ConnectionClosedBeforeAudio):
                raise
            delay = 2 ** attempt
            if loop.time() + delay >= deadline:
                metrics.count("tts_retry_budget_exhausted")
                raise
            metrics.count("tts_retry")
            started = time.perf_counter()
            await asyncio.sleep(delay)
            metrics.observe("tts_retry_backoff", (time.perf_counter() - started) * 1000)


async def edge_pcm(text: str, voice: str, *, settings=None, metrics=None):
    """Decode one Edge synthesis request into bounded PCM16LE playback packets."""
    settings = settings or Settings()
    metrics = metrics or Metrics()
    decoder = av.CodecContext.create("mp3", "r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
    pending = bytearray()
    received = 0
    produced = False

    def push_frames(frames):
        for frame in frames:
            # Plane buffers can contain padding after the valid mono samples.
            pending.extend(bytes(frame.planes[0])[:frame.samples * 2])
            while len(pending) >= PCM_PACKET_BYTES:
                yield bytes(pending[:PCM_PACKET_BYTES])
                del pending[:PCM_PACKET_BYTES]

    def decode_packets(packets):
        for packet in packets:
            for frame in decoder.decode(packet):
                yield from push_frames(resampler.resample(frame))

    async with aclosing(edge_audio(text, voice, settings, metrics)) as stream:
        async for data in stream:
            received += len(data)
            if received > MAX_MP3_BYTES:
                raise ValueError("Edge TTS audio exceeds segment limit")
            started = time.perf_counter()
            for pcm in decode_packets(decoder.parse(data)):
                metrics.observe("tts_decode", (time.perf_counter() - started) * 1000)
                produced = True
                yield pcm
                started = time.perf_counter()

    if received:
        for pcm in decode_packets(decoder.parse(None)):
            produced = True
            yield pcm
        for frame in decoder.decode(None):
            for pcm in push_frames(resampler.resample(frame)):
                produced = True
                yield pcm
        for pcm in push_frames(resampler.resample(None)):
            produced = True
            yield pcm
    if pending:
        yield bytes(pending)
    elif not produced:
        raise ValueError("Edge TTS returned no decodable audio")
