import asyncio
import time

from .config import FRAME_MS, FRAME_SAMPLES
from .metrics import log

PREDICT_AFTER_FRAMES = (200 + FRAME_MS - 1) // FRAME_MS


def predict(pcm, turn_samples):
    import numpy as np
    from livekit.local_inference import EOT

    with EOT() as model:
        return model.predict(np.frombuffer(pcm, dtype="<i2"), turn_samples=turn_samples)


class LiveKitEndpoint:
    """One pending prediction per connection, off the audio loop."""

    def __init__(self, connection):
        from livekit.local_inference import EOT_MAX_SAMPLES, EOT_THRESHOLDS

        self.connection = connection
        self.window_frames = EOT_MAX_SAMPLES // FRAME_SAMPLES
        self.threshold = EOT_THRESHOLDS["zh"]
        self.task = None

    def update(self, item, event):
        if event == "speech_end" or not item.silence:
            if self.task and not self.task.done():
                self.task.cancel()
            self.task = None
        elif item.silence == PREDICT_AFTER_FRAMES:
            pcm = b"".join(item.frames[-self.window_frames:])
            samples = (len(item.frames) - item.preroll_frames) * FRAME_SAMPLES
            self.task = self.connection.spawn(self.score(item, pcm, samples))

    async def score(self, item, pcm, samples):
        core = self.connection
        started = time.monotonic()
        try:
            probability = await asyncio.to_thread(predict, pcm, samples)
        except Exception as error:
            core.metrics.count("eot_model_failure")
            log.warning("LiveKit EOT failed: %s", type(error).__name__)
            return
        if not core.live() or core.detector.current is not item or not item.silence:
            return
        item.end_probability = probability
        item.end_threshold = self.threshold
        core.metrics.observe("eot_inference", (time.monotonic() - started) * 1000)
        core.metrics.count("eot_model_predictions")
        core.metrics.count("eot_wait" if probability < self.threshold else "eot_likely_complete")
