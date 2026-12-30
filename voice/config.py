import math
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import load_dotenv

INPUT_HZ = 16000
DEFAULT_LLM_MODEL = "qwen3.7-flash"
OUTPUT_HZ = 24000
FRAME_SAMPLES = 512
FRAME_BYTES = FRAME_SAMPLES * 2
FRAME_MS = FRAME_SAMPLES * 1000 // INPUT_HZ


@dataclass(frozen=True)
class Settings:
    origin: str = "http://localhost:8000"
    access_key: str = field(default="", repr=False)
    lk_url: str = "ws://localhost:7880"
    lk_key: str = field(default="devkey", repr=False)
    lk_secret: str = field(default="secret", repr=False)
    mode: str = "demo"
    vad_mode: str = "auto"
    eot_mode: str = "rules"
    playback_mode: str = "pcm"
    asr_provider: str = "whisper"
    paraformer_model: str = ""
    paraformer_device: str = "cuda:0"
    whisper_model: str = ""
    whisper_device: str = "cpu"
    whisper_compute: str = "int8"
    whisper_language: str = "zh"
    llm_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = DEFAULT_LLM_MODEL
    llm_key: str = field(default="", repr=False)
    agent_enabled: bool = False
    music_service_url: str = ""
    tts_provider: str = "edge"
    edge_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_url: str = "https://api.openai.com/v1"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"
    tts_key: str = field(default="", repr=False)
    max_sessions: int = 8
    ttl: int = 1800
    idle: int = 180
    asr_timeout: float = 15
    llm_timeout: float = 20
    tts_timeout: float = 20
    tts_connect_timeout: float = 10
    tts_first_packet_timeout: float = 20
    tts_idle_timeout: float = 60
    tts_retry_budget: float = 20
    vad_on: float = 0.55
    vad_off: float = 0.35
    eot_min: int = 320
    eot_max: int = 1200
    eot_fixed: int = 0
    barge_in: bool = True

    def __post_init__(self):
        if self.music_service_url:
            if self.mode == "real" and self.asr_provider == "paraformer" and self.paraformer_device != "cpu":
                raise ValueError("Set PARAFORMER_DEVICE=cpu when enabling the music service")
            music = urlsplit(self.music_service_url)
            if (music.scheme != "http" or music.hostname not in {"127.0.0.1", "localhost", "::1"}
                    or music.username is not None or music.path not in ("", "/")
                    or music.query or music.fragment or not music.port):
                raise ValueError("MUSIC_SERVICE_URL requires a loopback HTTP origin with a port")
        origin = urlsplit(self.origin)
        lk = urlsplit(self.lk_url)
        if (origin.scheme not in {"http", "https"} or not origin.hostname
                or origin.username or origin.path or origin.query or origin.fragment):
            raise ValueError("APP_ORIGIN must be a bare HTTP(S) origin")
        if lk.scheme not in {"ws", "wss"} or not lk.hostname or lk.username:
            raise ValueError("LIVEKIT_URL must be a WS(S) URL")
        local = origin.hostname in {"localhost", "127.0.0.1", "::1"}
        if not local and (
            origin.scheme != "https" or lk.scheme != "wss" or len(self.access_key) < 24
            or self.lk_key == "devkey" or len(self.lk_secret) < 32
        ):
            raise ValueError("Public deployment requires HTTPS, WSS and strong non-dev keys")
        if self.mode not in {"demo", "real"} or self.vad_mode not in {"auto", "energy", "silero"}:
            raise ValueError("Invalid VOICE_MODE or VAD_MODE")
        if self.tts_provider not in {"edge", "openai"} or not self.edge_voice.strip():
            raise ValueError("Set TTS_PROVIDER=edge|openai and a valid EDGE_TTS_VOICE")
        if self.asr_provider not in {"whisper", "paraformer"}:
            raise ValueError("Set ASR_PROVIDER=whisper|paraformer")
        if self.eot_mode not in {"rules", "hybrid"} or self.playback_mode not in {"pcm", "webrtc"}:
            raise ValueError("Set EOT_MODE=rules|hybrid and PLAYBACK_MODE=pcm|webrtc")
        if self.mode == "real":
            model_setting, path = (("PARAFORMER_MODEL", self.paraformer_model)
                                   if self.asr_provider == "paraformer" else ("WHISPER_MODEL", self.whisper_model))
            if not self.llm_key or not path.strip():
                raise ValueError(f"Real mode requires {model_setting} and LLM_API_KEY")
        if self.mode == "real" and self.tts_provider == "openai" and not self.tts_key:
            raise ValueError("TTS_PROVIDER=openai requires TTS_API_KEY")
        if not (1 <= self.max_sessions <= 64 and 60 <= self.ttl <= 86400
                and 10 <= self.idle <= 3600):
            raise ValueError("Invalid session capacity or timeout")
        if not all(math.isfinite(v) and 0 < v <= 120 for v in (
            self.asr_timeout, self.llm_timeout, self.tts_timeout, self.tts_connect_timeout,
            self.tts_first_packet_timeout, self.tts_idle_timeout, self.tts_retry_budget
        )):
            raise ValueError("Provider timeouts must be in (0, 120]")
        if not (0 <= self.vad_off < self.vad_on <= 1 and 128 <= self.eot_min <= self.eot_max <= 3000
                and (self.eot_fixed == 0 or 128 <= self.eot_fixed <= 3000)):
            raise ValueError("Invalid VAD or EOT thresholds")

    @classmethod
    def from_env(cls):
        load_dotenv()
        names = dict(origin="APP_ORIGIN", access_key="APP_ACCESS_KEY", lk_url="LIVEKIT_URL",
                     lk_key="LIVEKIT_API_KEY", lk_secret="LIVEKIT_API_SECRET", mode="VOICE_MODE",
                     vad_mode="VAD_MODE", asr_provider="ASR_PROVIDER",
                     eot_mode="EOT_MODE", playback_mode="PLAYBACK_MODE",
                     paraformer_model="PARAFORMER_MODEL", paraformer_device="PARAFORMER_DEVICE",
                     whisper_model="WHISPER_MODEL", whisper_device="WHISPER_DEVICE",
                     whisper_compute="WHISPER_COMPUTE", whisper_language="WHISPER_LANGUAGE",
                     llm_url="LLM_URL", llm_model="LLM_MODEL", llm_key="LLM_API_KEY",
                     agent_enabled="AGENT_ENABLED",
                     music_service_url="MUSIC_SERVICE_URL",
                     tts_provider="TTS_PROVIDER", edge_voice="EDGE_TTS_VOICE",
                     tts_url="TTS_URL", tts_model="TTS_MODEL", tts_voice="TTS_VOICE", tts_key="TTS_API_KEY",
                     max_sessions="MAX_SESSIONS", ttl="SESSION_TTL_SECONDS", idle="IDLE_SECONDS",
                     asr_timeout="ASR_TIMEOUT", llm_timeout="LLM_TIMEOUT", tts_timeout="TTS_TIMEOUT",
                     tts_connect_timeout="TTS_CONNECT_TIMEOUT", tts_first_packet_timeout="TTS_FIRST_PACKET_TIMEOUT",
                     tts_idle_timeout="TTS_IDLE_TIMEOUT", tts_retry_budget="TTS_RETRY_BUDGET",
                     vad_on="VAD_ON", vad_off="VAD_OFF", eot_min="EOT_MIN_MS",
                     eot_max="EOT_MAX_MS", eot_fixed="EOT_FIXED_MS", barge_in="BARGE_IN")
        defaults = cls()
        values = {}
        for name, env in names.items():
            if env not in os.environ:
                continue
            value = os.environ[env]
            default = getattr(defaults, name)
            if isinstance(default, bool):
                if value.lower() not in {"true", "false"}:
                    raise ValueError(f"{env} must be true or false")
                values[name] = value.lower() == "true"
            else:
                values[name] = type(default)(value)
        return cls(**values)
