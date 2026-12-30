import json
import logging
import math
import time
from collections import Counter, defaultdict, deque

log = logging.getLogger("uvicorn.error.voice")


class Metrics:
    def __init__(self):
        self.counters = Counter()
        self.samples = defaultdict(lambda: deque(maxlen=2048))

    def count(self, name, value=1):
        self.counters[name] += value

    def observe(self, name, ms):
        self.samples[name].append(round(ms, 3))

    def tts_failure(self, stage, error):
        # Never log exception bodies, which may include URLs or request headers.
        self.count("tts_failure_" + stage)
        log.warning("tts_failure stage=%s error=%s", stage, type(error).__name__)

    def snapshot(self):
        timings = {}
        for key, window in self.samples.items():
            values = sorted(window)
            timings[key] = {
                "n": len(values),
                "p50": values[math.ceil(len(values) * 0.5) - 1],
                "p95": values[math.ceil(len(values) * 0.95) - 1],
                "p99": values[math.ceil(len(values) * 0.99) - 1],
                "mean": round(sum(values) / len(values), 3),
            }
        return {"counters": dict(self.counters), "timings_ms": timings}

    def span(self, stage, start, trace_id, span_id, **ids):
        milliseconds = (time.monotonic() - start) * 1000
        self.observe(stage, milliseconds)
        log.info("%s", json.dumps({"stage": stage, "elapsed_ms": round(milliseconds, 2),
                                    "trace_id": trace_id, "span_id": span_id, **ids}))
