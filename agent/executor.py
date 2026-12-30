import asyncio
import json
import math

from .events import ToolCallEvent, ToolError, ToolResultEvent
from .registry import ToolRegistry


class ToolInputError(ValueError):
    """A user-facing domain error raised by a trusted tool."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate argument")
        result[key] = value
    return result


class ToolExecutor:
    def __init__(self, registry: ToolRegistry, timeout_seconds: float = 5.0):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        self.registry = registry
        self.timeout_seconds = timeout_seconds

    async def execute(self, call: ToolCallEvent) -> ToolResultEvent:
        def failure(code: str, message: str) -> ToolResultEvent:
            return ToolResultEvent(call.call_id, call.name, error=ToolError(code, message))

        tool = self.registry.get(call.name) if isinstance(call.name, str) else None
        if tool is None:
            return failure("unknown_tool", "工具未注册。")
        try:
            args = json.loads(call.arguments, object_pairs_hook=_unique_object)
            # JSON decoding accepts NaN, Infinity and overflowing exponents in Python.
            json.dumps(args, allow_nan=False)
            if not tool.validator.is_valid(args):
                return failure("invalid_arguments", "参数不符合工具的 JSON Schema。")
        except (TypeError, ValueError, RecursionError):
            return failure("invalid_arguments", "参数必须是合法的 JSON 对象。")

        deadline = asyncio.timeout(self.timeout_seconds)
        try:
            async with deadline:
                result = await tool.handler(**args)
            if deadline.expired():
                return failure("timeout", "工具执行超时。")
            if not isinstance(result, dict):
                raise TypeError("Expected a JSON object")
            json.dumps(result, allow_nan=False)
            return ToolResultEvent(call.call_id, call.name, result=result)
        except asyncio.CancelledError:
            raise
        except ToolInputError as error:
            return failure("invalid_arguments", str(error))
        except TimeoutError:
            if deadline.expired():
                return failure("timeout", "工具执行超时。")
            return failure("execution_error", "工具执行失败。")
        except Exception:
            # Do not pass internal exception messages or tracebacks to the model.
            return failure("execution_error", "工具执行失败。")
