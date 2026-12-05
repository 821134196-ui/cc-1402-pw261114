"""Expression AST: leaf comparisons plus AND / OR / NOT with three-valued logic.

The AST itself is storage-agnostic. The engine (engine.py) drives it against
compressed blocks; evaluate_scalar is the reference semantics used by the
row-wise oracle in the tests.
"""

from dataclasses import dataclass

from .tri import Tri, tri_and, tri_or, tri_not

EQ = "="
NE = "!="
LT = "<"
LE = "<="
GT = ">"
GE = ">="

_OPS = {
    EQ: lambda a, b: a == b,
    NE: lambda a, b: a != b,
    LT: lambda a, b: a < b,
    LE: lambda a, b: a <= b,
    GT: lambda a, b: a > b,
    GE: lambda a, b: a >= b,
}


@dataclass(frozen=True)
class Cmp:
    """column <op> literal, e.g. Cmp('age', '>=', 18)."""

    column: str
    op: str
    literal: int

    def compare(self, value: int | None) -> Tri:
        """Tri-state result for one stored value (None == SQL NULL)."""
        if value is None:
            return Tri.NULL
        return Tri.TRUE if _OPS[self.op](value, self.literal) else Tri.FALSE


@dataclass(frozen=True)
class And:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Or:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Not:
    child: "Expr"


Expr = Cmp | And | Or | Not


def evaluate_scalar(expr: Expr, row: dict[str, int | None]) -> Tri:
    """Reference three-valued evaluation of one fully materialized row."""
    if isinstance(expr, Cmp):
        return expr.compare(row[expr.column])
    if isinstance(expr, And):
        return tri_and(
            evaluate_scalar(expr.left, row), evaluate_scalar(expr.right, row)
        )
    if isinstance(expr, Or):
        return tri_or(
            evaluate_scalar(expr.left, row), evaluate_scalar(expr.right, row)
        )
    return tri_not(evaluate_scalar(expr.child, row))
