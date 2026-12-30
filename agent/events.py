from dataclasses import dataclass, field
from typing import Literal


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
    type: Literal["tool_result"] = field(default="tool_result", init=False)

    def __post_init__(self):
        if (self.result is None) == (self.error is None):
            raise ValueError("A tool result must contain exactly one of result or error")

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
