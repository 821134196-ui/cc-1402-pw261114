"""Three-valued logic: exhaustive truth tables and randomized columnar checks.

The engine is driven over *real compressed columns* (all three codecs,
per-block auto selection, and NULLs) and checked against a row-wise oracle
that materializes every value and evaluates the same AST.
"""

import random
import unittest

from columnar import (
    And,
    Cmp,
    DICTIONARY,
    Engine,
    Not,
    Or,
    RLE,
    RAW,
    Table,
    Tri,
    build_table,
)
from columnar.blocks import DecodedBlock
from columnar.expr import evaluate_scalar


class TruthTableTests(unittest.TestCase):
    """Kleene/SQL three-valued truth tables including NULL."""

    def test_and_table(self):
        from columnar.tri import tri_and

        table = {
            (Tri.TRUE, Tri.TRUE): Tri.TRUE,
            (Tri.TRUE, Tri.FALSE): Tri.FALSE,
            (Tri.FALSE, Tri.TRUE): Tri.FALSE,
            (Tri.FALSE, Tri.FALSE): Tri.FALSE,
            (Tri.TRUE, Tri.NULL): Tri.NULL,
            (Tri.NULL, Tri.TRUE): Tri.NULL,
            (Tri.FALSE, Tri.NULL): Tri.FALSE,   # FALSE dominates
            (Tri.NULL, Tri.FALSE): Tri.FALSE,
            (Tri.NULL, Tri.NULL): Tri.NULL,
        }
        for (a, b), expected in table.items():
            self.assertEqual(tri_and(a, b), expected)

    def test_or_table(self):
        from columnar.tri import tri_or

        table = {
            (Tri.TRUE, Tri.TRUE): Tri.TRUE,
            (Tri.TRUE, Tri.FALSE): Tri.TRUE,
            (Tri.FALSE, Tri.TRUE): Tri.TRUE,
            (Tri.FALSE, Tri.FALSE): Tri.FALSE,
            (Tri.FALSE, Tri.NULL): Tri.NULL,
            (Tri.NULL, Tri.FALSE): Tri.NULL,
            (Tri.TRUE, Tri.NULL): Tri.TRUE,     # TRUE dominates
            (Tri.NULL, Tri.TRUE): Tri.TRUE,
            (Tri.NULL, Tri.NULL): Tri.NULL,
        }
        for (a, b), expected in table.items():
            self.assertEqual(tri_or(a, b), expected)

    def test_not_table(self):
        from columnar.tri import tri_not

        self.assertEqual(tri_not(Tri.TRUE), Tri.FALSE)
        self.assertEqual(tri_not(Tri.FALSE), Tri.TRUE)
        self.assertEqual(tri_not(Tri.NULL), Tri.NULL)

    def test_null_comparison_is_null_for_every_operator(self):
        for op in ("=", "!=", "<", "<=", ">", ">="):
            self.assertEqual(Cmp("c", op, 0).compare(None), Tri.NULL)


def _random_expr(rng: random.Random, columns: list[str], depth: int = 0):
    if depth >= 3 or rng.random() < 0.4:
        return Cmp(rng.choice(columns), rng.choice(["=", "!=", "<", "<=", ">", ">="]),
                   rng.randint(0, 50))
    kind = rng.choice([And, Or, Not])
    if kind is Not:
        return Not(_random_expr(rng, columns, depth + 1))
    return kind(
        _random_expr(rng, columns, depth + 1),
        _random_expr(rng, columns, depth + 1),
    )


class ColumnarThreeValuedLogicTests(unittest.TestCase):
    def _oracle(self, table: Table, expr) -> list[Tri]:
        n = table.row_count
        rows = [
            {name: _materialize(table[name], i) for name in table.columns}
            for i in range(n)
        ]
        return [evaluate_scalar(expr, row) for row in rows]

    def test_randomized_against_rowwise_oracle(self):
        rng = random.Random(20261205)
        for seed in range(40):
            rng.seed(1000 + seed)
            n = rng.randint(1, 257)
            block_size = rng.choice([1, 7, 16, 32, 64])
            data = {}
            for col in ("a", "b", "c"):
                values = [
                    None if rng.random() < 0.25 else rng.randint(0, 100)
                    for _ in range(n)
                ]
                data[col] = values
            codec_choice = rng.choice(["auto", RAW, RLE, DICTIONARY])
            codecs = {col: codec_choice for col in data}
            table = build_table("t", data, block_size=block_size, codecs=codecs)

            for _ in range(8):
                expr = _random_expr(rng, list(data.keys()))
                engine = Engine(table)
                got = engine.run(expr)
                expected = self._oracle(table, expr)
                self.assertEqual(got, expected,
                                 f"seed={seed} codec={codec_choice} expr={expr}")
                # WHERE semantics: NULL never passes.
                self.assertEqual(
                    engine.run_truth(expr),
                    [t is Tri.TRUE for t in expected],
                )

    def test_known_null_propagation_patterns_on_compressed_data(self):
        # One RLE block, one dictionary block, one raw block — all with NULLs.
        data = {
            "a": [5, 5, None, 5] + [1, 2, 3, None] + [99, -7, None, 4],
            "b": [None, 1, 1, None] + [9, 9, None, 9] + [0, None, 2, 8],
        }
        table = build_table(
            "t",
            data,
            block_size=4,
            codecs={"a": RLE, "b": DICTIONARY},
        )
        cases = [
            And(Cmp("a", "=", 5), Cmp("b", "=", 1)),
            Or(Cmp("a", "=", 5), Cmp("b", "=", 1)),
            Not(And(Cmp("a", ">", 0), Or(Cmp("b", "<", 5), Cmp("a", "!=", 5)))),
        ]
        for expr in cases:
            got = Engine(table).run(expr)
            self.assertEqual(got, self._oracle(table, expr), str(expr))


def _materialize(column, row: int):
    """Decode one value straight from the compressed blocks (test helper)."""
    block_index = column.block_of_row(row)
    block = column.blocks[block_index]
    decoded = DecodedBlock.decode(block)
    local = row - block_index * column.block_size
    value = decoded.values[local]
    return None if value is Tri.NULL else value


if __name__ == "__main__":
    unittest.main()
