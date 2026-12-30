import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .executor import ToolInputError
from .registry import ToolRegistry, ToolSchema

OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


async def calculate(a: int | float, operator: str, b: int | float) -> dict:
    if operator == "/" and b == 0:
        raise ToolInputError("除数不能为零。")
    try:
        value = OPERATIONS[operator](a, b)
    except OverflowError as error:
        raise ToolInputError("计算结果超出数值范围。") from error
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolInputError("计算结果超出数值范围。")
    return {"value": value}


async def current_time(timezone: str) -> dict:
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ToolInputError("请提供有效的 IANA 时区名称。") from error
    now = datetime.now(zone)
    return {"timezone": timezone, "time": now.isoformat(timespec="seconds")}


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSchema(
        name="calculate",
        description="仅在需要计算两个已知数的结果时使用。按 a 运算符 b 的顺序执行一次四则运算，除数不能为零。",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "operator": {"type": "string", "enum": list(OPERATIONS)},
                "b": {"type": "number"},
            },
            "required": ["a", "operator", "b"],
            "additionalProperties": False,
        },
    ), calculate)
    registry.register(ToolSchema(
        name="current_time",
        description="查询指定时区此刻的日期和时间。timezone 使用 IANA 名称，例如 Asia/Shanghai。解释时区概念时无需调用。",
        parameters={
            "type": "object",
            "properties": {"timezone": {"type": "string", "minLength": 1, "maxLength": 128}},
            "required": ["timezone"],
            "additionalProperties": False,
        },
    ), current_time)
    return registry
