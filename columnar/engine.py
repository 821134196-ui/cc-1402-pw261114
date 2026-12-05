"""Short-circuit expression engine over compressed, nullable columnar blocks.

Evaluation strategy
-------------------
A query carries an *active set*: rows whose final result is not yet decided
and which therefore may still require reading another column.

Leaves are evaluated block by block and only open blocks that contain at
least one active row; every opened block goes through the shared LRU
:class:`BlockCache`, so a block decompressed for one predicate is reused by
the next instead of being decoded twice.

At AND/OR nodes the active set shrinks as soon as a row becomes decided:

* ``a AND b`` — a FALSE row is final (FALSE AND anything == FALSE); TRUE and
  NULL rows continue because ``TRUE AND NULL == NULL``.
* ``a OR  b`` — a TRUE row is final (TRUE OR anything == TRUE); FALSE and
  NULL rows continue because ``FALSE OR NULL == NULL``.
* ``NOT`` never reads a column and never changes the active set.

Thus a "heavy" later column is read only for the blocks and rows that still
influence the result.
"""

from dataclasses import dataclass, field

from .blocks import BlockCache, CompressedBlock
from .expr import And, Cmp, Expr, Not, Or
from .table import Table
from .tri import Tri, tri_and, tri_not, tri_or


@dataclass
class Metrics:
    """Cost counters for one query run."""

    blocks_touched: int = 0          # block read requests (hits + misses)
    block_cache_hits: int = 0        # served from cache, no decode
    block_cache_misses: int = 0      # paid a real decode
    bytes_read: int = 0              # compressed bytes of miss blocks
    bytes_decompressed: int = 0      # uncompressed bytes produced by misses
    comparisons: int = 0             # leaf comparisons actually evaluated
    column_reads: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "blocks_touched": self.blocks_touched,
            "block_cache_hits": self.block_cache_hits,
            "block_cache_misses": self.block_cache_misses,
            "bytes_read": self.bytes_read,
            "bytes_decompressed": self.bytes_decompressed,
            "comparisons": self.comparisons,
            "column_reads": dict(self.column_reads),
        }


class Engine:
    def __init__(self, table: Table, cache_capacity: int = 256):
        self.table = table
        self.cache = BlockCache(capacity=cache_capacity)
        self.metrics = Metrics()

    # ------------------------------------------------------------ run ----

    def run(self, expr: Expr) -> list[Tri]:
        """Evaluate expr for every row; reset per-query counters first."""
        self.metrics = Metrics()
        states, _active = self._eval(expr, list(range(self.table.row_count)))
        # NULL rows returned as "still active" are simply NULL final results.
        return states  # type: ignore[return-value]

    def run_truth(self, expr: Expr) -> list[bool]:
        """SQL WHERE semantics: TRUE passes, FALSE and NULL do not."""
        return [t is Tri.TRUE for t in self.run(expr)]

    # ----------------------------------------------------- evaluation ----

    def _eval(
        self, expr: Expr, active: list[int]
    ) -> tuple[list[Tri | None], list[int]]:
        if isinstance(expr, Cmp):
            return self._eval_leaf(expr, active)
        if isinstance(expr, Not):
            states, still_active = self._eval(expr.child, active)
            for r in active:
                states[r] = tri_not(states[r])
            return states, still_active
        if isinstance(expr, And):
            return self._eval_and(expr, active)
        if isinstance(expr, Or):
            return self._eval_or(expr, active)
        raise TypeError(f"unknown expression node: {expr!r}")

    def _eval_and(
        self, expr: And, active: list[int]
    ) -> tuple[list[Tri | None], list[int]]:
        states: list[Tri | None] = [None] * self.table.row_count

        left_states, _ = self._eval(expr.left, active)
        for r in active:
            states[r] = left_states[r]
        # FALSE is final. TRUE and NULL rows can still be changed by the
        # right operand (TRUE AND NULL == NULL), so they stay active.
        survivors = [r for r in active if left_states[r] is not Tri.FALSE]

        right_states, _ = self._eval(expr.right, survivors)
        next_active: list[int] = []
        for r in survivors:
            combined = tri_and(states[r], right_states[r])
            states[r] = combined
            if combined is Tri.NULL:
                next_active.append(r)  # an outer OR could still rescue it
        return states, next_active

    def _eval_or(
        self, expr: Or, active: list[int]
    ) -> tuple[list[Tri | None], list[int]]:
        states: list[Tri | None] = [None] * self.table.row_count

        left_states, _ = self._eval(expr.left, active)
        for r in active:
            states[r] = left_states[r]
        # TRUE is final. FALSE and NULL rows can still be changed by the
        # right operand (FALSE OR NULL == NULL), so they stay active.
        survivors = [r for r in active if left_states[r] is not Tri.TRUE]

        right_states, _ = self._eval(expr.right, survivors)
        next_active: list[int] = []
        for r in survivors:
            combined = tri_or(states[r], right_states[r])
            states[r] = combined
            if combined is Tri.NULL:
                next_active.append(r)  # an outer AND could still decide it
        return states, next_active

    def _eval_leaf(
        self, leaf: Cmp, active: list[int]
    ) -> tuple[list[Tri | None], list[int]]:
        states: list[Tri | None] = [None] * self.table.row_count
        if not active:
            return states, []

        column = self.table[leaf.column]
        self.metrics.column_reads[leaf.column] = (
            self.metrics.column_reads.get(leaf.column, 0) + 1
        )

        # Group active rows by the block they live in. Blocks with no active
        # row are never opened — that is the block-level short circuit.
        by_block: dict[int, list[int]] = {}
        for row in active:
            by_block.setdefault(column.block_of_row(row), []).append(row)

        for block_index, rows in sorted(by_block.items()):
            block = column.blocks[block_index]
            decoded, hit = self.cache.get_or_load(
                (leaf.column, block_index), block, on_decompress=self._on_miss
            )
            self.metrics.blocks_touched += 1
            if hit:
                self.metrics.block_cache_hits += 1
            else:
                self.metrics.block_cache_misses += 1
            for row in rows:
                local = row - block_index * column.block_size
                value = decoded.values[local]
                states[row] = leaf.compare(None if value is Tri.NULL else value)
                self.metrics.comparisons += 1

        # A leaf has no later column of its own; the undecided (NULL) rows are
        # handed back for the parent combinator to keep or drop.
        return states, [r for r in active if states[r] is Tri.NULL]

    # ------------------------------------------------------- cache side ----

    def _on_miss(self, block: CompressedBlock) -> None:
        # Real I/O/decode cost is paid exactly once per (column, block).
        self.metrics.bytes_read += block.compressed_size
        self.metrics.bytes_decompressed += block.decompressed_size
