from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from inspect import iscoroutinefunction

from jsonschema import Draft202012Validator

ToolHandler = Callable[..., Awaitable[dict]]


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    schema: ToolSchema
    validator: Draft202012Validator
    handler: ToolHandler
    external: bool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, schema: ToolSchema, handler: ToolHandler, *, external: bool = False) -> None:
        """External handlers receive a private execution keyword for tracking a job."""
        if not schema.name.strip() or schema.name in self._tools:
            raise ValueError("Tool name must be nonempty and unique")
        if not iscoroutinefunction(handler):
            raise TypeError("Tool handlers must be async functions")
        # Keep the advertised parameters and the validator on the same private snapshot.
        snapshot = ToolSchema(**asdict(schema))
        Draft202012Validator.check_schema(snapshot.parameters)
        if snapshot.parameters.get("type") != "object":
            raise ValueError("Tool parameters must describe a JSON object")
        if external and "execution" in snapshot.parameters.get("properties", {}):
            raise ValueError("execution is reserved for external job tracking")
        validator = Draft202012Validator(snapshot.parameters, format_checker=Draft202012Validator.FORMAT_CHECKER)
        self._tools[schema.name] = RegisteredTool(snapshot, validator, handler, external)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": asdict(tool.schema)} for tool in self._tools.values()]
