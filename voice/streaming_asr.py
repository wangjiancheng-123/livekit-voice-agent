import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from .config import FRAME_BYTES, FRAME_MS
from .metrics import Metrics


class StreamingASR(Protocol):
    chunk_frames: int

    async def feed(self, pcm: bytes, *, final: bool = False) -> str: ...


class Paraformer:
    chunk_size = (0, 8, 4)

    def __init__(self, model_path: str, device: str, metrics: Metrics):
        path = Path(model_path).resolve()
        required = ("configuration.json", "config.yaml", "model.pt", "am.mvn", "tokens.json", "seg_dict")
        if not all((path / name).is_file() for name in required):
            raise ValueError("PARAFORMER_MODEL must point to a complete local streaming Paraformer model")

        import torch
        from funasr import AutoModel

        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"PARAFORMER_DEVICE={device} requires working PyTorch CUDA")
        self.model = AutoModel(model=str(path), device=device, disable_update=True,
                               disable_pbar=True, disable_log=True)
        self.metrics = metrics
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paraformer")
        try:
            stream = self.open_stream()
            # Run CUDA's first inference before the application starts accepting audio.
            self.executor.submit(stream.decode, bytes(2 * stream.chunk_bytes + FRAME_BYTES), True).result()
        except BaseException:
            self.executor.shutdown(cancel_futures=True)
            raise

    def open_stream(self):
        return ParaformerStream(self)

    async def close(self):
        await asyncio.to_thread(self.executor.shutdown, cancel_futures=True)


class ParaformerStream:
    # Each model unit is 60 ms, so 8 units align with 15 of our 32 ms audio frames.
    chunk_frames = Paraformer.chunk_size[1] * 60 // FRAME_MS
    chunk_bytes = chunk_frames * FRAME_BYTES

    def __init__(self, provider: Paraformer):
        self.provider = provider
        self.cache = {}
        self.text = ""
        self.failed = False

    async def feed(self, pcm: bytes, *, final: bool = False) -> str:
        loop = asyncio.get_running_loop()
        queued = time.monotonic()
        text, started, finished = await loop.run_in_executor(self.provider.executor, self.decode, pcm, final)
        self.provider.metrics.observe("asr_queue", (started - queued) * 1000)
        self.provider.metrics.observe("asr_compute", (finished - started) * 1000)
        return text

    def decode(self, pcm: bytes, final: bool) -> tuple[str, float, float]:
        import numpy as np

        if self.failed:
            raise RuntimeError("A previous Paraformer chunk failed")
        started = time.monotonic()
        try:
            for offset in range(0, len(pcm), self.chunk_bytes):
                block = pcm[offset:offset + self.chunk_bytes]
                audio = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768
                result = self.provider.model.generate(
                    input=audio, cache=self.cache, is_final=final and offset + self.chunk_bytes >= len(pcm),
                    chunk_size=list(self.provider.chunk_size), encoder_chunk_look_back=4,
                    decoder_chunk_look_back=1,
                )
                self.text += "".join(part["text"] for part in result)
            return self.text, started, time.monotonic()
        except Exception:
            self.failed = True
            raise
