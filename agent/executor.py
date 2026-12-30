import asyncio
import json
import math

from .events import ToolCallEvent, ToolError, ToolExecution, ToolResultEvent, ToolStatus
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
        self.pending = set()

    async def execute(self, call: ToolCallEvent, execution: ToolExecution | None = None) -> ToolResultEvent:
        execution = execution or ToolExecution(call.call_id)
        if execution.call_id != call.call_id or execution.status != ToolStatus.PENDING:
            raise ValueError("Invalid tool execution")

        def failure(code: str, message: str, status=ToolStatus.FAILED) -> ToolResultEvent:
            execution.status = status
            return ToolResultEvent(call.call_id, call.name, error=ToolError(code, message), status=status)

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

        if tool.external and "execution" in args:
            return failure("invalid_arguments", "参数不符合工具的 JSON Schema。")
        execution.external = tool.external
        execution.status = ToolStatus.RUNNING

        async def invoke():
            if tool.external:
                return await tool.handler(**args, execution=execution)
            return await tool.handler(**args)

        task = asyncio.create_task(invoke())
        self.pending.add(task)

        def observe_job(job):
            # The handler may have stopped waiting while a shielded job continued.
            if not job.cancelled():
                job.exception()

        def finished(done):
            self.pending.discard(done)
            execution.handler_done = True
            if execution.external_task is not None:
                execution.external_task.add_done_callback(observe_job)
            if not done.cancelled():
                # Consume late errors without returning a late value to the caller.
                done.exception()
            elif execution.wait_cancelled and not tool.external:
                execution.status = ToolStatus.CANCELLED

        task.add_done_callback(finished)

        def cancel_wait():
            execution.wait_cancelled = True
            execution.status = ToolStatus.UNKNOWN
            task.cancel()

        try:
            done, _ = await asyncio.wait({task}, timeout=self.timeout_seconds)
            if not done:
                cancel_wait()
                # Let cooperative handlers run their finally blocks, without
                # waiting indefinitely for a handler that ignores cancellation.
                await asyncio.sleep(0)
                execution.handler_done = task.done()
                if task.cancelled() and not tool.external:
                    execution.status = ToolStatus.CANCELLED
                return failure("timeout", "工具执行超时。", execution.status)
            execution.handler_done = True
            if task.cancelled():
                status = ToolStatus.UNKNOWN if tool.external else ToolStatus.CANCELLED
                return failure("cancelled", "工具执行已中断。", status)
            result = task.result()
            job = execution.external_task
            if job is not None and (not job.done() or job.cancelled() or job.exception() is not None):
                return failure("result_unknown", "工具执行结果尚未确认。", ToolStatus.UNKNOWN)
            if not isinstance(result, dict):
                raise TypeError("Expected a JSON object")
            json.dumps(result, allow_nan=False)
            execution.status = ToolStatus.SUCCEEDED
            return ToolResultEvent(call.call_id, call.name, result=result)
        except asyncio.CancelledError:
            cancel_wait()
            raise
        except ToolInputError as error:
            if execution.external_task is not None:
                return failure("result_unknown", "工具执行结果尚未确认。", ToolStatus.UNKNOWN)
            return failure("invalid_arguments", str(error))
        except Exception:
            # Do not pass internal exception messages or tracebacks to the model.
            status = ToolStatus.UNKNOWN if tool.external else ToolStatus.FAILED
            return failure("execution_error", "工具执行失败。", status)
