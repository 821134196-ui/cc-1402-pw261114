"""Three-valued logic (SQL-style): TRUE / FALSE / NULL."""

from enum import IntEnum


class Tri(IntEnum):
    FALSE = 0
    TRUE = 1
    NULL = 2

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return self.name


def tri_and(a: Tri, b: Tri) -> Tri:
    """SQL AND. FALSE dominates; NULL survives only when no side is FALSE."""
    if a is Tri.FALSE or b is Tri.FALSE:
        return Tri.FALSE
    if a is Tri.NULL or b is Tri.NULL:
        return Tri.NULL
    return Tri.TRUE


def tri_or(a: Tri, b: Tri) -> Tri:
    """SQL OR. TRUE dominates; NULL survives only when no side is TRUE."""
    if a is Tri.TRUE or b is Tri.TRUE:
        return Tri.TRUE
    if a is Tri.NULL or b is Tri.NULL:
        return Tri.NULL
    return Tri.FALSE


def tri_not(a: Tri) -> Tri:
    if a is Tri.NULL:
        return Tri.NULL
    return Tri.TRUE if a is Tri.FALSE else Tri.FALSE
