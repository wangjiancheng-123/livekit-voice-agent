import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import asdict

from .events import AgentEvent, ChatEvent, ChatFinishEvent, TextEvent, ToolCallEvent, ToolExecution, ToolStatus
from .executor import ToolExecutor
from .prompts import agent_system_prompt


class AgentLoopError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _before_deadline(deadline: float) -> asyncio.Timeout:
    # A consumer may have held an event past the deadline. Do not start more work.
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError("Agent loop deadline exceeded")
    return asyncio.timeout_at(deadline)


class AgentLoop:
    def __init__(self, chat_events: Callable[..., AsyncIterator[ChatEvent]], executor: ToolExecutor,
                 *, max_rounds: int = 4, total_timeout: float = 30.0,
                 max_tokens: int = 256, max_total_tokens: int = 1024):
        if any(type(n) is not int or n <= 0 for n in (max_rounds, max_tokens, max_total_tokens)):
            raise ValueError("Round and token limits must be positive integers")
        if not math.isfinite(total_timeout) or total_timeout <= 0:
            raise ValueError("total_timeout must be positive and finite")
        self.chat_events = chat_events
        self.executor = executor
        self.max_rounds = max_rounds
        self.total_timeout = total_timeout
        self.max_tokens = max_tokens
        self.max_total_tokens = max_total_tokens

    async def run(self, messages: list[dict], *, tool_choice="auto",
                  executions: dict[str, ToolExecution] | None = None) -> AsyncIterator[AgentEvent]:
        executions = {} if executions is None else executions
        music = self.executor.registry.get("generate_music") is not None
        context = [{"role": "system", "content": agent_system_prompt(music=music)}, *messages]
        tools = self.executor.registry.schemas()
        remaining = self.max_total_tokens
        deadline = asyncio.get_running_loop().time() + self.total_timeout
        for round_number in range(1, self.max_rounds + 1):
            budget = min(self.max_tokens, remaining)
            calls = []
            text = []
            finish = None
            stream = self.chat_events(context, tools=tools, tool_choice=tool_choice, max_tokens=budget)
            async with aclosing(stream):
                while True:
                    # Keep the deadline out of the consumer's task while an event is yielded.
                    async with _before_deadline(deadline):
                        event = await anext(stream, None)
                    if event is None:
                        break
                    if finish is not None:
                        raise AgentLoopError("invalid_response")
                    if isinstance(event, TextEvent):
                        text.append(event.text)
                        yield event
                    elif isinstance(event, ToolCallEvent):
                        calls.append(event)
                    elif isinstance(event, ChatFinishEvent):
                        finish = event
                    else:
                        raise AgentLoopError("invalid_response")

            if finish is None or finish.finish_reason != ("tool_calls" if calls else "stop"):
                raise AgentLoopError("invalid_response")
            # If the provider omits usage, reserve the full requested allowance.
            used = finish.completion_tokens if finish.completion_tokens is not None else budget
            if used > budget:
                raise AgentLoopError("token_limit")
            remaining -= used
            if not calls:
                if not "".join(text).strip():
                    raise AgentLoopError("empty_response")
                return
            if round_number == self.max_rounds:
                raise AgentLoopError("round_limit")
            if remaining <= 0:
                raise AgentLoopError("token_limit")

            ids = {call.call_id for call in calls}
            if len(ids) != len(calls) or ids.intersection(executions):
                raise AgentLoopError("duplicate_call_id")
            executions.update((call.call_id, ToolExecution(call.call_id)) for call in calls)
            context.append({
                "role": "assistant", "content": "".join(text) or None,
                "tool_calls": [
                    {"id": call.call_id, "type": "function",
                     "function": {"name": call.name, "arguments": call.arguments}}
                    for call in calls
                ],
            })
            try:
                for call in calls:
                    yield call
                    async with _before_deadline(deadline):
                        result = await self.executor.execute(call, executions[call.call_id])
                    content = {"ok": result.ok, "result": result.result,
                               "error": asdict(result.error) if result.error else None}
                    if result.status in (ToolStatus.UNKNOWN, ToolStatus.CANCELLED):
                        content["status"] = result.status
                        if executions[call.call_id].external_running is not None:
                            content["external_running"] = executions[call.call_id].external_running
                    context.append({"role": "tool", "tool_call_id": call.call_id,
                                    "content": json.dumps(content, ensure_ascii=False, allow_nan=False)})
                    yield result
            finally:
                for call in calls:
                    execution = executions[call.call_id]
                    if execution.status == ToolStatus.PENDING:
                        execution.status = ToolStatus.CANCELLED
            # A forced first choice must not force the model to repeat it indefinitely.
            tool_choice = "auto"
