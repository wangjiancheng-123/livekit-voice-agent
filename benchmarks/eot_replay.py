"""Evaluate endpoint state transitions on illustrative frame timelines."""
from dataclasses import replace
from statistics import median

from voice.config import FRAME_BYTES, FRAME_MS, Settings
from voice.turn import TurnDetector

# Each span is voiced frames, silence frames and the partial available at the pause.
CASES = (
    ("short_question", [(13, 65, "几点开门？")]),
    ("statement_then_detail", [(19, 15, "我的地址"), (20, 65, "我的地址在上海。")]),
    ("hesitation", [(12, 23, "因为"), (23, 65, "因为下午有预约。")]),
    ("self_correction", [(14, 13, "那个"), (24, 65, "改成周一下午吧。")]),
    ("long_pause", [(20, 39, "然后"), (16, 65, "然后再联系我。")]),
    ("complete_then_detail", [(21, 15, "明天出发。"), (21, 65, "明天出发，下午抵达。")]),
)
VOICE = (1600).to_bytes(2, "little", signed=True) * (FRAME_BYTES // 2)
SILENCE = bytes(FRAME_BYTES)


def replay(spans, fixed):
    detector = TurnDetector(replace(Settings(), eot_fixed=fixed))
    cursor = 0
    endpoints = []
    for count, pause, text in spans:
        for _ in range(count):
            cursor += 1
            detector.feed(VOICE, 0.9, cursor * FRAME_MS / 1000, False)
        if detector.current:
            detector.current.partial = text
            detector.current.stable = True
        true_end = cursor
        for _ in range(pause):
            cursor += 1
            event, _ = detector.feed(SILENCE, 0.06, cursor * FRAME_MS / 1000, False)
            if event == "speech_end":
                endpoints.append(cursor)
    final = next((n for n in endpoints if n >= true_end), None)
    return any(n < true_end for n in endpoints), None if final is None else (final - true_end) * FRAME_MS


if __name__ == "__main__":
    for fixed in (200, 480, 800, 1000, 1500, 0):
        outcomes = [replay(spans, fixed) for _, spans in CASES]
        delays = [delay for _, delay in outcomes if delay is not None]
        print(f"{str(fixed or 'dynamic'):>7}  premature={sum(early for early, _ in outcomes)}/{len(CASES)}"
              f"  missed={len(CASES) - len(delays)}  endpoint_p50_ms={median(delays) if delays else 'N/A'}")
