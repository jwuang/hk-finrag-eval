"""The calculator accepts bounded financial arithmetic and reports tool errors as data."""

import json
from types import MappingProxyType

import pytest

from src.generation.python_sandbox import (
    CALCULATE_FINANCIAL_METRIC_TOOL,
    evaluate_expression,
    execute_calculate_tool,
)
from src.schemas import ToolCallTrace


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("yoy_growth(120, 100)", 20),
        ("yoy_growth(80, 100)", -20),
        ("yoy_growth(-5, -10)", -50),
        ("cagr(121, 100, 2)", 10),
        ("cagr(0, 100, 2)", -100),
        ("margin_pct(-15, 60)", -25),
        ("-2**2 + +5 * 8 / 2 - 3", 13),
        ("2**3**2", 512),
        ("2**-2", 0.25),
        ("abs(-5) + round(3.25, 1) + round(1.6)", 10.2),
        ("round(126, -1)", 130),
        ("min([5, -3, 8]) + max((1, 9))", 6),
        ("max(-7, -2, -4) - min(3, 4)", -5),
        ("sum((2 * 2, -3), 10)", 11),
        ("sum([])", 0),
        ("round(margin_pct(sum([3, 2]), 20), 2)", 25),
    ],
)
def test_scalar_math(expression: str, expected: float) -> None:
    assert evaluate_expression(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "1/0",
        "0**-1",
        "margin_pct(3, 0)",
        "yoy_growth(1, 0)",
        "cagr(4, 0, 1)",
        "cagr(4, -1, 1)",
        "cagr(4, 2, 0)",
        "cagr(4, 2, -1)",
        "cagr(-1, 2, 2)",
        "10**999999",
        "1**(50+51)",
        "1**-101",
        "nan",
        "inf",
        "1e999",
        "1e308 * 10",
        "min(1, 1e999)",
        "(-1)**0.5",
        "round(1, 0.5)",
        "min(1)",
        "max([])",
        "sum(1, 2)",
        "sum([1], [2])",
        "min([0], 2)",
        "abs([1])",
        "sum([[1]])",
        "[1,2]",
        "(1,2)",
        "sum()",
        "",
        "1+" * 512 + "1",
        "1+" * 50 + "1",
    ],
)
def test_invalid_math(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate_expression(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "open('/etc/passwd')",
        "(1).__class__.__base__.__subclasses__()",
        "lambda x: x",
        "[x for x in (1,2)]",
        "sum(x for x in [1,2])",
        "eval('1+1')",
        "exec('x=1')",
        "True + 1",
        "False",
        "'a' * 1000",
        "b'1'",
        "2j",
        "None",
        "(1).real",
        "(1, 2)[0]",
        "x = 1",
        "(x := 1)",
        "import math",
        "for x in [1]: x",
        "while True: pass",
        "round(3, ndigits=2)",
        "max(*[1,2])",
        "abs(**{})",
        "sqrt(9)",
        "2 // 1",
        "3 % 2",
        "1 << 3",
        "1 < 2",
    ],
)
def test_rejects_syntax_outside_the_grammar(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate_expression(expression)


def test_tool_contract_and_success() -> None:
    tool = CALCULATE_FINANCIAL_METRIC_TOOL
    assert tool["type"] == "function"
    function = tool["function"]
    assert function["name"] == "calculate_financial_metric" and function["strict"] is True
    params = function["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["required"]) == set(params["properties"]) == {"expression", "description"}
    assert all(field["type"] == "string" for field in params["properties"].values())
    args = {"expression": "yoy_growth(120,100)", "description": "Revenue growth, percent"}
    expected = ToolCallTrace(name=function["name"], arguments=args, result=20.0)
    assert execute_calculate_tool(MappingProxyType(args)) == expected
    assert execute_calculate_tool(json.dumps(args)) == expected


@pytest.mark.parametrize(
    "arguments",
    [
        "{",
        "[]",
        "null",
        "42",
        {},
        {"expression": "2"},
        {"expression": 2, "description": "result"},
        {"expression": "2", "description": None},
        {"expression": "2", "description": "result", "extra": True},
        {"expression": "1/0", "description": "result"},
        {"expression": "True + 1", "description": "result"},
        {"expression": object(), "description": "result"},
    ],
)
def test_invalid_tool_arguments_return_serializable_errors(
    arguments: dict[str, object] | str,
) -> None:
    trace = execute_calculate_tool(arguments)
    assert trace.name == "calculate_financial_metric" and trace.error and trace.result is None
    assert ToolCallTrace.model_validate_json(trace.model_dump_json()) == trace
    if isinstance(arguments, dict) and isinstance(arguments.get("expression"), str):
        assert trace.arguments == arguments
