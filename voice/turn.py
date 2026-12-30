import math
import re
from array import array
from collections import deque
from dataclasses import dataclass

from .config import FRAME_BYTES, FRAME_MS, INPUT_HZ, Settings

MAX_UTTERANCE_FRAMES = 20_000 // FRAME_MS


def energy(pcm: bytes) -> float:
    samples = array("h", pcm)
    return math.sqrt(sum(x * x for x in samples) / max(1, len(samples))) / 32768


def pitch(pcm: bytes) -> int | None:
    samples = array("h", pcm)[::4]
    power = sum(x * x for x in samples)
    if power < len(samples) * 100**2:
        return None
    scores = []
    for lag in range(12, 51):
        left, right = samples[:-lag], samples[lag:]
        scale = math.sqrt(sum(x*x for x in left) * sum(x*x for x in right))
        scores.append(sum(x*y for x, y in zip(left, right)) / scale if scale else 0)
    for i in range(1, len(scores) - 1):
        if scores[i] >= 0.72 and scores[i - 1] < scores[i] >= scores[i + 1]:
            return INPUT_HZ // (4 * (i + 12))
    return None


class Framer:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes):
        self.buffer.extend(data)
        size = len(self.buffer) // FRAME_BYTES * FRAME_BYTES
        frames = [bytes(self.buffer[i:i + FRAME_BYTES]) for i in range(0, size, FRAME_BYTES)]
        del self.buffer[:size]
        return frames


INCOMPLETE = re.compile(r"(?:然后|因为|但是|如果|就是|那个|还有|或者|比如|而且)[，。！？,.!? ]*$")
BACKCHANNELS = {"嗯", "嗯嗯", "哦", "啊", "好", "对", "是", "是的", "好的", "好好", "对对", "行"}
INTERRUPT = re.compile(r"^(?:请)?(?:等一下|等一等|等会儿|停一下|先停|打住|打断一下|等等|别说了|stop|wait)", re.I)


def normalized(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def interrupt_intent(text: str, voiced_ms: int, stable: bool, final: bool) -> bool:
    clean = normalized(text)
    if INTERRUPT.match(clean):
        return voiced_ms >= 96
    if voiced_ms < 320 or not clean or clean in BACKCHANNELS:
        return False
    return len(clean) >= 4 and (stable or final)


@dataclass
class Utterance:
    id: int
    started: float
    overlap: bool
    frames: list[bytes]
    voiced_frames: int
    silence: int = 0
    partial: str = ""
    stable: bool = False
    confirmed: bool = False
    paused: bool = False
    tail_energy: float = 0
    tail_pitch: int | None = None
    previous_pitch: int | None = None
    end_probability: float | None = None
    end_threshold: float = 0.0
    preroll_frames: int = 0

    @property
    def voiced_ms(self):
        return self.voiced_frames * FRAME_MS


class TurnDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.preroll = deque(maxlen=10)
        self.onset = 0
        self.sequence = 0
        self.pause_ema = 0.0
        self.current: Utterance | None = None

    def threshold(self, item: Utterance) -> int:
        cfg = self.settings
        if cfg.eot_fixed:
            return cfg.eot_fixed
        target = 580 + self.pause_ema * 0.6
        text = item.partial.strip()
        if INCOMPLETE.search(text):
            target += 410
        elif item.end_probability is not None:
            return cfg.eot_max if item.end_probability < item.end_threshold else cfg.eot_min
        elif text.endswith(("。", "？", "！", "?", "!")) or (
            item.stable and len(normalized(text)) >= 5
        ):
            target -= 180
        if item.voiced_ms < 320:
            target += 90
        if item.tail_energy < 0.018:
            target -= 45
        if item.tail_pitch and item.previous_pitch:
            target += -45 if item.tail_pitch < 0.85 * item.previous_pitch else 0
        return round(max(cfg.eot_min, min(cfg.eot_max, target)))

    def feed(self, frame: bytes, score: float, now: float, overlap: bool):
        item = self.current
        if item is None:
            self.preroll.append(frame)
            self.onset = self.onset + 1 if score >= self.settings.vad_on else 0
            if self.onset < 3:
                return None, None
            self.sequence += 1
            self.current = Utterance(self.sequence, now, overlap, list(self.preroll), self.onset)
            self.current.preroll_frames = len(self.preroll) - self.onset
            self.preroll.clear()
            return "speech_start", self.current

        item.frames.append(frame)
        if score < self.settings.vad_off:
            if not item.silence:
                item.tail_pitch = pitch(item.frames[-2])
                if len(item.frames) > 6:
                    item.previous_pitch = pitch(item.frames[-6])
            item.silence += 1
        else:
            item.end_probability = None
            if 3 <= item.silence and score >= self.settings.vad_on:
                self.pause_ema = 0.8 * self.pause_ema + 0.2 * item.silence * FRAME_MS
            item.silence = 0
            item.voiced_frames += 1
            item.tail_energy = 0.65 * item.tail_energy + 0.35 * energy(frame)
        if item.silence * FRAME_MS >= self.threshold(item) or len(item.frames) >= MAX_UTTERANCE_FRAMES:
            self.current = None
            self.onset = 0
            return "speech_end", item
        return None, item


class TextCommit:
    # ASCII dots, colons and slashes often belong to numbers, dates, acronyms or URLs.
    STRONG = "。！？\n"
    WEAK = "，、；"

    def __init__(self):
        self.pending = ""
        self.first = True

    def feed(self, delta: str, final: bool = False, low_buffer: bool = True):
        self.pending += delta
        while self.pending:
            start = 5 if self.first and low_buffer else 10
            soft_limit = 24 if low_buffer else 44
            boundary = self.boundary(start, soft_limit, final)
            if boundary is None:
                return
            part, self.pending = self.pending[:boundary], self.pending[boundary:]
            if part.strip():
                self.first = False
                yield part

    def boundary(self, start, soft_limit, final):
        for index, char in enumerate(self.pending, 1):
            if (char in self.STRONG and index >= start) or (char in self.WEAK and index >= soft_limit):
                return index
            if index >= soft_limit and char.isspace():
                return index
        return len(self.pending) if final else None
