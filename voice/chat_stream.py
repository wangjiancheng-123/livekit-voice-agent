import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

from agent.events import ChatEvent, ChatFinishEvent, TextEvent, ToolCallEvent

MAX_CALLS = 16
MAX_ARGUMENT_CHARS = 16384


class ChatStreamError(RuntimeError):
    """A response failed to reach a valid, executable boundary."""


@dataclass
class _Call:
    call_id: str = ""
    name: str = ""
    arguments: str = ""

    def append(self, delta: dict) -> None:
        if delta.get("type") not in (None, "function"):
            raise ChatStreamError("Unsupported tool type")
        call_id = delta.get("id")
        if call_id is not None and not isinstance(call_id, str):
            raise ChatStreamError("Invalid tool call ID")
        if call_id:
            if self.call_id and self.call_id != call_id:
                raise ChatStreamError("Inconsistent tool call ID")
            self.call_id = call_id
        function = delta.get("function")
        if function is None:
            return
        if not isinstance(function, dict):
            raise ChatStreamError("Malformed function delta")
        name = function.get("name")
        arguments = function.get("arguments")
        if name is not None:
            if not isinstance(name, str):
                raise ChatStreamError("Invalid function name")
            self.name += name
        if arguments is not None:
            if not isinstance(arguments, str):
                raise ChatStreamError("Invalid function arguments")
            self.arguments += arguments
        if len(self.name) > 256 or len(self.arguments) > MAX_ARGUMENT_CHARS:
            raise ChatStreamError("Tool call exceeds size limit")

    def complete(self) -> ToolCallEvent:
        if not self.call_id.strip() or not self.name.strip():
            raise ChatStreamError("Incomplete tool identity")
        try:
            args = json.loads(self.arguments)
        except (ValueError, RecursionError):
            raise ChatStreamError("Incomplete or invalid tool JSON") from None
        if not isinstance(args, dict):
            raise ChatStreamError("Tool arguments must be a JSON object")
        return ToolCallEvent(self.call_id, self.name, self.arguments)


def _finish_calls(calls: dict[int, _Call], reason: str | None) -> list[ToolCallEvent]:
    if reason == "stop" and not calls:
        return []
    if reason != "tool_calls" or not calls or set(calls) != set(range(len(calls))):
        raise ChatStreamError("Incomplete model response")
    # Validate the entire batch before exposing even the first executable call.
    batch = [calls[index].complete() for index in range(len(calls))]
    if len({call.call_id for call in batch}) != len(batch):
        raise ChatStreamError("Duplicate tool call IDs")
    return batch


async def parse_chat_events(data: AsyncIterator[bytes]) -> AsyncIterator[ChatEvent]:
    calls: dict[int, _Call] = {}
    reason = None
    completion_tokens = None
    async for value in data:
        if value == b"[DONE]":
            for call in _finish_calls(calls, reason):
                yield call
            yield ChatFinishEvent(reason, completion_tokens)
            return
        try:
            packet = json.loads(value)
        except (ValueError, RecursionError):
            raise ChatStreamError("Invalid SSE JSON") from None
        if not isinstance(packet, dict) or packet.get("error"):
            raise ChatStreamError("Model returned an error event")
        usage = packet.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
            count = usage["completion_tokens"]
            if type(count) is not int or count < 0:
                raise ChatStreamError("Invalid token count")
            completion_tokens = count
        choices = packet.get("choices")
        if choices == []:
            continue
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ChatStreamError("Invalid model choice")
        choice = choices[0]
        if reason is not None or choice.get("index", 0) != 0:
            raise ChatStreamError("Unexpected choice after completion")
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            raise ChatStreamError("Invalid model delta")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise ChatStreamError("Invalid text delta")
        fragments = delta.get("tool_calls")
        if fragments is not None:
            if not isinstance(fragments, list):
                raise ChatStreamError("Invalid tool call list")
            for fragment in fragments:
                index = fragment.get("index") if isinstance(fragment, dict) else None
                if type(index) is not int or not 0 <= index < MAX_CALLS:
                    raise ChatStreamError("Invalid tool call index")
                calls.setdefault(index, _Call()).append(fragment)
        reason = choice.get("finish_reason")
        if reason not in (None, "stop", "tool_calls"):
            raise ChatStreamError("Model response truncated or rejected")
        if content:
            yield TextEvent(content)
    raise ChatStreamError("SSE ended before [DONE]")
