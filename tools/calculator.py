"""Safe AST-based mathematical calculator tool."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from models.schemas import ToolResult

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class CalculatorInput(BaseModel):
    """Validated input schema for mathematical calculations."""

    expression: str = Field(
        ...,
        min_length=1,
        description="Mathematical expression to evaluate (e.g., '(1450 - 1120) / 1120 * 100').",
    )


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTANTS:
        return _SAFE_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        args = [_eval_ast(arg) for arg in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def run_calculator(expression: str) -> ToolResult:
    """Safely evaluate a mathematical expression and return a structured ToolResult."""
    try:
        validated = CalculatorInput(expression=expression.strip())
    except Exception as exc:
        return ToolResult(
            tool_name="calculator",
            success=False,
            error=f"Invalid calculator input: {exc}",
            error_type="validation_error",
        )

    try:
        parsed = ast.parse(validated.expression, mode="eval")
        value = _eval_ast(parsed)
    except ZeroDivisionError:
        return ToolResult(
            tool_name="calculator",
            success=False,
            error=f"Division by zero in expression '{validated.expression}'.",
            error_type="math_error",
        )
    except Exception as exc:
        return ToolResult(
            tool_name="calculator",
            success=False,
            error=f"Could not evaluate '{validated.expression}': {exc}",
            error_type="evaluation_error",
        )

    return ToolResult(
        tool_name="calculator",
        success=True,
        data={"expression": validated.expression, "result": value},
    )


def create_calculator_tool() -> StructuredTool:
    """Build a LangChain StructuredTool for mathematical calculations."""

    def _calculate(expression: str) -> str:
        return run_calculator(expression=expression).model_dump_json()

    return StructuredTool.from_function(
        func=_calculate,
        name="calculator",
        description=(
            "Evaluate mathematical expressions accurately (arithmetic, percentages, growth rates, "
            "powers, sqrt, log, trig). Use this whenever numerical computation is needed."
        ),
        args_schema=CalculatorInput,
    )
