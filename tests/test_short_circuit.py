"""Short-circuit behavior, mixed blocks, cache reuse, and predicate ordering."""

import unittest

from columnar import (
    And,
    Cmp,
    DICTIONARY,
    Engine,
    Or,
    RLE,
    RAW,
    build_table,
)
from columnar.blocks import BlockCache
from columnar.expr import evaluate_scalar
from columnar.tri import Tri


def _oracle(table, expr):
    n = table.row_count
    out = []
    for i in range(n):
        row = {}
        for name, col in table.columns.items():
            block = col.blocks[col.block_of_row(i)]
            from columnar.blocks import DecodedBlock

            value = DecodedBlock.decode(block).values[
                i - col.block_of_row(i) * col.block_size
            ]
            row[name] = None if value is Tri.NULL else value
        out.append(evaluate_scalar(expr, row))
    return out


class ShortCircuitTests(unittest.TestCase):
    def setUp(self):
        # 4 blocks of 4 rows = 16 rows.
        # cheap column 'a': mostly FALSE under a>=10 so an AND short-circuits
        # heavily; heavy column 'b' must then be read for very few rows.
        self.block_size = 4
        a = [1, 2, 3, 4,          # block 0: all  FALSE for a>=10
             10, 11, 12, 13,      # block 1: all  TRUE
             1, 20, 2, 21,        # block 2: mixed (FALSE,TRUE,FALSE,TRUE)
             1, 1, 1, 1]          # block 3: all  FALSE
        b = [100, 101, 102, 103,
             104, 105, 106, 107,
             108, 109, 110, 111,
             112, 113, 114, 115]
        self.table = build_table(
            "t",
            {"a": a, "b": b},
            block_size=self.block_size,
            codecs={"a": DICTIONARY, "b": RAW},
        )
        self.a = self.table["a"]
        self.b = self.table["b"]

    def test_blocks_with_no_surviving_rows_are_never_opened(self):
        engine = Engine(self.table)
        expr = And(Cmp("a", ">=", 10), Cmp("b", "<", 1000))
        result = engine.run(expr)
        self.assertEqual(result, _oracle(self.table, expr))
        m = engine.metrics

        # Left predicate reads all 4 blocks of 'a' (every row starts active).
        self.assertEqual(m.column_reads, {"a": 1, "b": 1})
        # 'b' is needed only in block 1 (all survive) and block 2 (2 survive):
        # blocks 0 and 3 contain no survivor and must never be decompressed.
        self.assertEqual(m.blocks_touched, 4 + 2)
        self.assertEqual(m.block_cache_misses, 6)
        self.assertEqual(m.block_cache_hits, 0)
        # 10 rows were resolved by 'a' alone; only 6 reach the 'b' comparison.
        self.assertEqual(m.comparisons, 16 + 6)
        # The bytes actually decompressed exclude the two untouched 'b' blocks.
        b_touched_bytes = self.b.blocks[1].compressed_size + self.b.blocks[2].compressed_size
        a_all_bytes = sum(blk.compressed_size for blk in self.a.blocks)
        self.assertEqual(m.bytes_read, a_all_bytes + b_touched_bytes)
        # Counter-check: reading ALL blocks would cost strictly more.
        self.assertLess(
            m.bytes_read,
            sum(blk.compressed_size for blk in self.a.blocks)
            + sum(blk.compressed_size for blk in self.b.blocks),
        )

    def test_mixed_block_contains_both_read_and_skipped_rows(self):
        """Block 2: rows 8,10 are FALSE on 'a' and skip 'b'; rows 9,11 read it."""
        engine = Engine(self.table)
        expr = And(Cmp("a", ">=", 10), Cmp("b", "=", 109))
        result = engine.run(expr)
        self.assertEqual(result, _oracle(self.table, expr))

        # Only row 9 survives with b==109 -> TRUE; row 11 gets FALSE.
        self.assertEqual(result[9], Tri.TRUE)
        self.assertEqual(result[8], Tri.FALSE)       # decided by 'a', no 'b' read
        self.assertEqual(result[10], Tri.FALSE)
        self.assertEqual(result[11], Tri.FALSE)      # 'b' read, comparison false

        m = engine.metrics
        # Block 2 of 'b' was opened exactly once, serving only 2 of its 4 rows.
        self.assertEqual(m.column_reads["b"], 1)
        self.assertEqual(m.comparisons, 16 + 6)      # 16 on 'a', 6 survivors on 'b'
        # Prove per-row granularity inside block 2: exactly its local rows 1
        # and 3 survive the 'a' predicate; local rows 0 and 2 skip 'b' even
        # though the block holding them was decompressed for the survivors.
        self.assertEqual(
            [r for r in (8, 9, 10, 11) if _a_true(self.a, r)],
            [9, 11],
        )
        # And block 2 of 'b' was among the decompressed blocks while blocks
        # 0 and 3 (zero survivors) were not touched at all.
        self.assertEqual(m.blocks_touched, 6)

    def test_or_short_circuits_on_true(self):
        engine = Engine(self.table)
        # a <= 4 is TRUE for blocks 0 and 3; 'b' is read only for the
        # FALSE rows of 'a' (block 1: 4 rows, block 2: 2 rows = 6 rows,
        # spanning 2 blocks). The NULL-free TRUE rows never reach 'b'.
        expr = Or(Cmp("a", "<=", 4), Cmp("b", ">", 200))
        result = engine.run(expr)
        self.assertEqual(result, _oracle(self.table, expr))
        m = engine.metrics
        self.assertEqual(m.comparisons, 16 + 6)
        self.assertEqual(m.blocks_touched, 4 + 2)

    def test_null_rows_keep_going_through_and(self):
        data = {
            "a": [None, 5, 1, None, 0, 2],   # NULL must not short-circuit AND
            "b": [1, 1, 1, 2, 2, 2],
        }
        table = build_table("t", data, block_size=2,
                            codecs={"a": DICTIONARY, "b": RLE})
        engine = Engine(table)
        expr = And(Cmp("a", ">", 0), Cmp("b", "=", 1))
        result = engine.run(expr)
        self.assertEqual(result, _oracle(table, expr))
        # a>0 -> [NULL, T, T, NULL, F, T]; b==1 -> [T, T, T, F, F, F]
        # row 0: NULL AND T  -> NULL (NULL row had to keep reading 'b')
        # row 1,2: TRUE AND TRUE -> TRUE
        # row 3: NULL AND F  -> FALSE (FALSE dominates, NULL resolved)
        # row 4: FALSE -> short-circuited, 'b' never read
        # row 5: TRUE AND FALSE -> FALSE
        self.assertEqual(
            result,
            [Tri.NULL, Tri.TRUE, Tri.TRUE, Tri.FALSE, Tri.FALSE, Tri.FALSE],
        )
        # All 6 rows compared on 'a'. The 5 non-FALSE survivors
        # (3 TRUE + 2 NULL) reach 'b'; row 4 alone never reads it.
        self.assertEqual(engine.metrics.comparisons, 6 + 5)


class BlockCacheReuseTests(unittest.TestCase):
    def test_decompressed_block_reused_by_later_predicate(self):
        table = build_table(
            "t",
            {"a": [1, 2, 3, 4, 5, 6], "b": [6, 5, 4, 3, 2, 1]},
            block_size=3,
            codecs={"a": RLE, "b": RLE},
        )
        engine = Engine(table)
        # Two predicates on column 'a': the second must hit the cache for
        # every block instead of decompressing again.
        expr = And(Cmp("a", ">", 0), Cmp("a", "<", 100))
        engine.run(expr)
        m = engine.metrics
        self.assertEqual(m.block_cache_misses, 2)   # 2 blocks of 'a'
        self.assertEqual(m.block_cache_hits, 2)     # reused by 2nd predicate
        self.assertEqual(m.blocks_touched, 4)
        # bytes_read / decompressed count only real decodes, never hits.
        self.assertEqual(
            m.bytes_decompressed,
            sum(blk.decompressed_size for blk in table["a"].blocks),
        )

    def test_cache_reused_across_queries_on_same_engine(self):
        table = build_table(
            "t", {"a": list(range(12))}, block_size=4, codecs={"a": DICTIONARY}
        )
        engine = Engine(table)
        engine.run(Cmp("a", ">", 1))
        first = engine.metrics.block_cache_misses
        self.assertEqual(first, 3)
        engine.run(Cmp("a", "<", 9))                # same engine, warm cache
        self.assertEqual(engine.metrics.block_cache_misses, 0)
        self.assertEqual(engine.metrics.block_cache_hits, 3)

    def test_lru_eviction(self):
        table = build_table(
            "t", {"a": list(range(20))}, block_size=2, codecs={"a": RAW}
        )
        cache = BlockCache(capacity=2)
        col = table["a"]
        keys = [("a", i) for i in range(3)]
        cache.get_or_load(keys[0], col.blocks[0])
        cache.get_or_load(keys[1], col.blocks[1])
        cache.get_or_load(keys[2], col.blocks[2])   # evicts block 0
        self.assertEqual(cache.evictions, 1)
        self.assertNotIn(keys[0], cache)
        self.assertIn(keys[1], cache)
        self.assertIn(keys[2], cache)
        _decoded, hit = cache.get_or_load(keys[1], col.blocks[1])
        self.assertTrue(hit)


class PredicateOrderingTests(unittest.TestCase):
    def setUp(self):
        # Selective 'flag' column (RLE, tiny) vs. rare 'score' hit on a heavy
        # column: ordering should change decompression volume and comparisons.
        n = 16
        flag = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        score = list(range(1000, 1000 + n))
        self.table = build_table(
            "t",
            {"flag": flag, "score": score},
            block_size=4,
            codecs={"flag": RLE, "score": RAW},
        )

    def test_selective_first_decompresses_less(self):
        selective = And(Cmp("flag", "=", 1), Cmp("score", ">", 0))
        wasteful = And(Cmp("score", ">", 0), Cmp("flag", "=", 1))

        eng_selective = Engine(self.table)
        eng_selective.run(selective)
        eng_wasteful = Engine(self.table)
        eng_wasteful.run(wasteful)

        ms, mw = eng_selective.metrics, eng_wasteful.metrics
        # Both produce identical answers...
        self.assertEqual(
            eng_selective.run(selective),
            Engine(self.table).run(wasteful),
        )
        # ...but selective-first never opens score blocks 0..2 (all filtered).
        self.assertLess(ms.blocks_touched, mw.blocks_touched)
        self.assertEqual(ms.blocks_touched, 4 + 1)   # all flag blocks, 1 score block
        self.assertEqual(mw.blocks_touched, 4 + 4)
        self.assertLess(ms.bytes_decompressed, mw.bytes_decompressed)
        self.assertLess(ms.comparisons, mw.comparisons)
        self.assertEqual(ms.comparisons, 16 + 4)     # 16 flag rows, 4 score rows
        self.assertEqual(mw.comparisons, 16 + 16)

    def test_or_ordering_inverse_effect(self):
        # For OR the TRUE-heavy predicate should come first to short-circuit.
        good = Or(Cmp("flag", "=", 0), Cmp("score", ">", 10**9))
        bad = Or(Cmp("score", ">", 10**9), Cmp("flag", "=", 0))
        eng_good = Engine(self.table)
        eng_good.run(good)
        eng_bad = Engine(self.table)
        eng_bad.run(bad)
        self.assertLess(eng_good.metrics.comparisons, eng_bad.metrics.comparisons)
        self.assertLess(
            eng_good.metrics.bytes_decompressed,
            eng_bad.metrics.bytes_decompressed,
        )


def _a_true(column, row):
    from columnar.blocks import DecodedBlock

    block = column.blocks[column.block_of_row(row)]
    value = DecodedBlock.decode(block).values[
        row - column.block_of_row(row) * column.block_size
    ]
    return value is not Tri.NULL and value >= 10


if __name__ == "__main__":
    unittest.main()
