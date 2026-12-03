"""Interpret bounded scalar arithmetic for the financial calculator tool."""

import ast
import json
import math
import operator
from collections.abc import Callable, Mapping
from typing import Any

from openai import pydantic_function_tool
from pydantic import BaseModel, ConfigDict

from src.schemas import ToolCallTrace


def _power(base: float, exponent: float) -> float:
    if abs(exponent) > 100:
        raise ValueError("absolute exponent must be at most 100")
    return math.pow(base, exponent)


def _round(value: float, digits: float = 0.0) -> float:
    if not digits.is_integer():
        raise ValueError("round precision must be an integer")
    return round(value, int(digits))


def _cagr(end: float, start: float, years: float) -> float:
    if start <= 0 or years <= 0:
        raise ValueError("CAGR start and years must be positive")
    return (math.pow(end / start, 1 / years) - 1) * 100


_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _power,
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": _round,
    "yoy_growth": lambda curr, prev: (curr - prev) / prev * 100,
    "cagr": _cagr,
    "margin_pct": lambda num, denom: num / denom * 100,
}


def _call(name: str, args: list[ast.expr]) -> float:
    if name in _FUNCTIONS:
        return _FUNCTIONS[name](*(_scalar(arg) for arg in args))
    if name not in {"min", "max", "sum"}:
        raise ValueError(f"unsupported function {name!r}")
    if args and isinstance(args[0], (ast.List, ast.Tuple)):
        values = [_scalar(item) for item in args[0].elts]
        if name == "sum" and len(args) in (1, 2):
            return sum(values, _scalar(args[1]) if len(args) == 2 else 0.0)
        if name != "sum" and len(args) == 1:
            return (min if name == "min" else max)(values)
    elif name != "sum" and len(args) >= 2:
        return (min if name == "min" else max)(_scalar(arg) for arg in args)
    raise ValueError(f"invalid arguments for {name}")


def _scalar(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _scalar(node.operand)
        value = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        value = _BINARY[type(node.op)](_scalar(node.left), _scalar(node.right))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        value = _call(node.func.id, node.args)
    else:
        raise ValueError(f"unsupported arithmetic syntax {type(node).__name__}")
    if not math.isfinite(value):
        raise ValueError("non-finite arithmetic value")
    return value


def evaluate_expression(expression: str) -> float:
    """Evaluate a finite financial expression. Growth and margin helpers return percentages."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 1024:
        raise ValueError("expected an expression of 1 to 1024 characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 128:
            raise ValueError("expression exceeds 128 syntax nodes")
        return _scalar(tree.body)
    except (ArithmeticError, SyntaxError, TypeError, RecursionError) as exc:
        raise ValueError(f"invalid arithmetic expression ({exc})") from exc


class _CalculateArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expression: str
    description: str


TOOL_NAME = "calculate_financial_metric"
CALCULATE_FINANCIAL_METRIC_TOOL = pydantic_function_tool(
    _CalculateArguments,
    name=TOOL_NAME,
    description=(
        "Calculate a metric from exact filing figures. Use numeric literals, +, -, *, /, **, "
        "abs, round, min, max, sum, yoy_growth(curr, prev), cagr(end, start, years), or "
        "margin_pct(num, denom). The three financial helpers return percentages. "
        "Describe the figures and their units in description."
    ),
)


def execute_calculate_tool(arguments: Mapping[str, Any] | str) -> ToolCallTrace:
    """Return a serializable result or an error the model can correct on its next turn."""
    trace = ToolCallTrace(
        name=TOOL_NAME, arguments={"raw": arguments} if isinstance(arguments, str) else {}
    )
    try:
        payload = json.loads(arguments) if isinstance(arguments, str) else arguments
        trace = ToolCallTrace(name=TOOL_NAME, arguments=payload)
        params = _CalculateArguments.model_validate(trace.arguments)
        trace.result = evaluate_expression(params.expression)
    except (ValueError, TypeError, RecursionError) as exc:
        trace.error = str(exc)
    return trace
