import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field

from agent.music import MusicLedger

MAX_HISTORY_CHARS = 3200


def token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


@dataclass
class Turn:
    id: int
    user: str
    heard: str = ""


@dataclass
class Session:
    id: str
    credential: bytes = field(repr=False)
    expires: float
    version: int = 0
    turns: list[Turn] = field(default_factory=list)
    turn_index: int = 0
    response_index: int = 0
    music: MusicLedger = field(default_factory=MusicLedger, repr=False)

    def add_turn(self, text: str) -> Turn:
        self.turn_index += 1
        turn = Turn(self.turn_index, text[:1500])
        self.turns.append(turn)
        self.trim()
        return turn

    def trim(self):
        while len(self.turns) > 1 and sum(len(t.user) + len(t.heard) for t in self.turns) > MAX_HISTORY_CHARS:
            self.turns.pop(0)

    def messages(self):
        messages = []
        for turn in self.turns:
            messages.append({"role": "user", "content": turn.user})
            if turn.heard:
                messages.append({"role": "assistant", "content": turn.heard})
        return messages


class MemoryStore:
    def __init__(self, ttl: int, capacity: int, clock=time.monotonic):
        self.ttl = ttl
        self.capacity = capacity
        self.clock = clock
        self.sessions: dict[str, Session] = {}

    def purge(self):
        now = self.clock()
        for key in list(self.sessions):
            if self.sessions[key].expires <= now:
                del self.sessions[key]

    def create(self):
        self.purge()
        if len(self.sessions) >= self.capacity:
            raise OverflowError("session store full")
        token = secrets.token_urlsafe(32)
        session = Session(secrets.token_hex(16), token_digest(token), self.clock() + self.ttl)
        self.sessions[session.id] = session
        return session, token

    def authenticate(self, session_id: str, token: str):
        self.purge()
        session = self.sessions.get(session_id)
        if session is None or not hmac.compare_digest(session.credential, token_digest(token)):
            raise PermissionError("invalid or expired resume credential")
        return session

    def renew(self, session: Session):
        session.expires = self.clock() + self.ttl
