import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class ToolStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"


@dataclass
class ToolExecution:
    """Owned by one response. A cancelled wait can outlive its handler."""

    call_id: str
    status: ToolStatus = ToolStatus.PENDING
    wait_cancelled: bool = False
    handler_done: bool = False
    external: bool = False
    request_id: str | None = None
    external_task: asyncio.Future | None = field(default=None, repr=False)

    @property
    def external_running(self) -> bool | None:
        """None when the adapter cannot observe the external job."""
        if self.external_task is None or self.external_task.cancelled():
            return None
        return not self.external_task.done()


@dataclass(frozen=True, slots=True)
class TextEvent:
    text: str
    type: Literal["text"] = field(default="text", init=False)


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    call_id: str
    name: str
    # The stream consumer assembles all argument fragments before dispatch.
    arguments: str
    type: Literal["tool_call"] = field(default="tool_call", init=False)


@dataclass(frozen=True, slots=True)
class ToolError:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    call_id: str
    name: str
    result: dict | None = None
    error: ToolError | None = None
    status: ToolStatus | None = None
    type: Literal["tool_result"] = field(default="tool_result", init=False)

    def __post_init__(self):
        if (self.result is None) == (self.error is None):
            raise ValueError("A tool result must contain exactly one of result or error")
        if self.status is None:
            object.__setattr__(self, "status", ToolStatus.SUCCEEDED if self.error is None else ToolStatus.FAILED)
        else:
            object.__setattr__(self, "status", ToolStatus(self.status))
        if self.status in (ToolStatus.PENDING, ToolStatus.RUNNING) or (
            (self.status == ToolStatus.SUCCEEDED) != (self.error is None)
        ):
            raise ValueError("Tool result and status disagree")

    @property
    def ok(self) -> bool:
        return self.error is None


AgentEvent = TextEvent | ToolCallEvent | ToolResultEvent


@dataclass(frozen=True, slots=True)
class ChatFinishEvent:
    """Terminal metadata for one model response, consumed by the loop."""
    finish_reason: Literal["stop", "tool_calls"]
    completion_tokens: int | None = None
    type: Literal["chat_finish"] = field(default="chat_finish", init=False)


ChatEvent = TextEvent | ToolCallEvent | ChatFinishEvent
