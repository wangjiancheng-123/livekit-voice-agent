import json
import struct
from dataclasses import dataclass

PROTOCOL = 1
TOPIC = "voice.v1"
MAX_PACKET = 8192
MAX_CONTROL = 1024
MAX_DELTA = 512


def encode(event: dict, pcm: bytes = b"") -> bytes:
    header = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode()
    if len(header) + len(pcm) + 2 > MAX_PACKET:
        raise ValueError("packet too big")
    return struct.pack("!H", len(header)) + header + pcm


@dataclass(frozen=True)
class Command:
    type: str
    response: int | None = None
    samples: int = 0
    underruns: int = 0


def decode_control(data: bytes, version: int) -> Command:
    if len(data) > MAX_CONTROL:
        raise ValueError("control too big")
    event = json.loads(data)
    if (not isinstance(event, dict) or type(event.get("v")) is not int or event["v"] != PROTOCOL
            or type(event.get("connection_version")) is not int or event["connection_version"] != version):
        raise ValueError("stale or malformed command")
    name = event.get("type")
    if name in ("hello", "ping", "leave", "playback_error"):
        return Command(name)
    if name not in ("playback_progress", "playback_end"):
        raise ValueError("unknown command")
    response, samples, underruns = event.get("response_id"), event.get("samples"), event.get("underruns", 0)
    if (type(response) is not int or type(samples) is not int or type(underruns) is not int
            or not (0 < response < 2**53 and 0 <= samples <= 24_000 * 300 and 0 <= underruns <= 10000)):
        raise ValueError("malformed playback progress")
    return Command(name, response, samples, underruns)
