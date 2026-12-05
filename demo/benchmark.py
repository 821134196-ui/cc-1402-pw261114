"""End-to-end demonstration and benchmark.

Run from the repository root:

    python3 -m demo.benchmark

It builds a realistic table on *real byte-level compressed blocks* (RLE /
dictionary / raw codecs, with null bitmaps), then shows:

  1. the stored vs. decompressed footprint of every column;
  2. three-valued-logic results (TRUE / FALSE / NULL) under SQL WHERE rules;
  3. one compressed block that mixes rows needing a later-column read with
     rows already resolved;
  4. how swapping predicate order changes decompression volume and branch
     cost, with identical answers;
  5. decompressed-block reuse through the LRU cache, including warm-cache
     reruns.
"""

import random

from columnar import (
    And,
    Cmp,
    DICTIONARY,
    Engine,
    Not,
    Or,
    RLE,
    RAW,
    Tri,
    build_table,
)
from columnar.blocks import CompressedBlock


N = 4096
BLOCK = 256


def build_orders():
    """Simulate an orders table with cheap selective columns + a heavy one."""
    rng = random.Random(7)

    status, region, amount, discount, priority = [], [], [], [], []
    for i in range(N):
        # 70 % shipped -> a status filter is highly selective
        code = 2 if rng.random() < 0.70 else rng.randint(0, 3)
        status.append(None if rng.random() < 0.02 else code)
        region.append(None if rng.random() < 0.05 else rng.randint(0, 3))
        # Heavy, high-cardinality column; mostly large amounts.
        amount.append(None if rng.random() < 0.01 else rng.randint(1_000, 50_000))
        # ~10 % of orders carry a big discount (> 40 %).
        discount.append(None if rng.random() < 0.3 else rng.randint(0, 99))
        # Block-clustered flag: only the last 4 blocks are priority orders.
        # Such clustering is what lets short-circuiting skip whole blocks.
        priority.append(1 if i // BLOCK >= 12 else 0)
    return build_table(
        "orders",
        {
            "status": status,
            "region": region,
            "amount": amount,
            "discount": discount,
            "priority": priority,
        },
        block_size=BLOCK,
        codecs={
            "status": RLE,
            "region": DICTIONARY,
            "amount": RAW,
            "discount": "auto",
            "priority": RLE,
        },
    )


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def show_footprint(table) -> None:
    section("1. Real compressed footprint (byte-level blocks + null bitmaps)")
    print(f"rows={table.row_count}  block_size={BLOCK}  "
          f"blocks/column={table.row_count // BLOCK}")
    print(f"{'column':<10}{'codec':<12}{'stored':>10}{'decoded':>10}{'ratio':>8}")
    for name, col in table.columns.items():
        stored = col.compressed_size()
        decoded = col.decompressed_size()
        codec_name = {RAW: "raw", RLE: "rle", DICTIONARY: "dict"}[col.blocks[0].codec]
        print(f"{name:<10}{codec_name:<12}{stored:>10}{decoded:>10}"
              f"{stored / decoded:>7.1%}")
    print(f"{'TOTAL':<10}{'':<12}{table.compressed_size():>10}"
          f"{table.decompressed_size():>10}"
          f"{table.compressed_size() / table.decompressed_size():>7.1%}")

    # Prove the bytes are real: serialize every block and reload it.
    blob = b"".join(b.to_bytes() for b in table["status"].blocks)
    print(f"serialized status column = {len(blob)} bytes "
          f"across {len(table['status'].blocks)} self-describing blocks")
    # Full round-trip check on blocks of every codec actually used.
    seen_codecs = {b.codec for col in table.columns.values() for b in col.blocks}
    for col in table.columns.values():
        for block in col.blocks:
            assert CompressedBlock.from_bytes(block.to_bytes()) == block
    print(f"serialize/deserialize round-trip: OK for codecs {sorted(seen_codecs)}")


def show_three_valued_logic(table) -> None:
    section("2. Three-valued logic on compressed, nullable columns")
    expr = And(
        Cmp("status", "=", 2),                 # shipped
        Or(Cmp("discount", ">", 40), Cmp("amount", "<", 5000)),
    )
    engine = Engine(table)
    result = engine.run(expr)
    counts = {Tri.TRUE: 0, Tri.FALSE: 0, Tri.NULL: 0}
    for t in result:
        counts[t] += 1
    print("expr: status = shipped AND (discount > 40 OR amount < 5000)")
    print(f"  TRUE rows (WHERE passes) : {counts[Tri.TRUE]}")
    print(f"  FALSE rows               : {counts[Tri.FALSE]}")
    print(f"  NULL rows (excluded too) : {counts[Tri.NULL]}")
    assert sum(counts.values()) == N
    assert engine.run_truth(expr).count(True) == counts[Tri.TRUE]

    # Hand-check the first rows against visible values.
    print("\nfirst 8 rows:")
    print(f"{'row':>4}{'status':>8}{'discount':>10}{'amount':>9}{'result':>9}")
    dec_status = table["status"].blocks[0]
    from columnar.blocks import DecodedBlock

    ds = DecodedBlock.decode(dec_status).values
    dd = DecodedBlock.decode(table["discount"].blocks[0]).values
    da = DecodedBlock.decode(table["amount"].blocks[0]).values
    for i in range(8):
        def cell(v):
            return "NULL" if v is Tri.NULL else str(v)
        print(f"{i:>4}{cell(ds[i]):>8}{cell(dd[i]):>10}{cell(da[i]):>9}"
              f"{result[i].name:>9}")

    # NOT must preserve NULL rather than turning it into TRUE.
    not_expr = Not(Cmp("discount", ">", 40))
    nr = Engine(table).run(not_expr)
    null_in = sum(1 for v in dd if v is Tri.NULL)
    print(f"\nNOT(discount > 40): NULL stays NULL "
          f"({nr[:BLOCK].count(Tri.NULL)} NULLs in first block, {null_in} stored)")


def show_mixed_block(table) -> None:
    section("3. One compressed block: rows that need a later read vs. rows that don't")
    # status block 0 contains both shipped (survive) and other/NULL (decided).
    engine = Engine(table)
    expr = And(Cmp("status", "=", 2), Cmp("amount", ">", 10_000))
    result = engine.run(expr)

    from columnar.blocks import DecodedBlock

    status_vals = DecodedBlock.decode(table["status"].blocks[0]).values
    amount_vals = DecodedBlock.decode(table["amount"].blocks[0]).values
    shipped = [i for i, v in enumerate(status_vals) if v == 2]
    decided_early = [i for i, v in enumerate(status_vals) if v is not Tri.NULL and v != 2]
    null_rows = [i for i, v in enumerate(status_vals) if v is Tri.NULL]

    print(f"block 0 of status: {len(shipped)} shipped rows read 'amount', "
          f"{len(decided_early)} non-shipped rows skipped it, "
          f"{len(null_rows)} NULL rows still read it (NULL cannot decide AND)")
    print(f"{'row':>4}{'status':>8}{'amount':>9}{'reads amount?':>15}{'result':>9}")
    for i in list(range(6)) + null_rows[:2]:
        reads = "yes" if (status_vals[i] == 2 or status_vals[i] is Tri.NULL) else "no"
        cell = lambda v: "NULL" if v is Tri.NULL else str(v)
        print(f"{i:>4}{cell(status_vals[i]):>8}{cell(amount_vals[i]):>9}"
              f"{reads:>15}{result[i].name:>9}")
    print(f"\nwhole-query comparisons: {engine.metrics.comparisons} "
          f"(a no-short-circuit scan would do {2 * N})")


def show_ordering(table) -> None:
    section("4. Predicate order changes cost, never the answer")
    header = (f"{'order':<40}{'blocks':>8}{'misses':>8}{'hits':>6}"
              f"{'bytes read':>12}{'bytes decoded':>15}{'compares':>10}")

    # --- 4a. Block-clustered predicate: whole blocks can be skipped --------
    # priority=1 occupies only the last 4 of 16 blocks; putting it first lets
    # the engine skip 12 entire blocks of the heavy raw 'amount' column.
    wasteful = And(Cmp("amount", ">", 0), Cmp("priority", "=", 1))
    selective = And(Cmp("priority", "=", 1), Cmp("amount", ">", 0))
    e_waste = Engine(table)
    r_waste = e_waste.run(wasteful)
    e_select = Engine(table)
    r_select = e_select.run(selective)
    assert r_waste == r_select, "ordering must not change results"

    print("4a. Block-clustered filter (priority=1 in 4 of 16 blocks)")
    print(header)
    for label, engine in (
        ("amount>0 FIRST", e_waste),
        ("priority=1 FIRST", e_select),
    ):
        m = engine.metrics
        print(f"{label:<40}{m.blocks_touched:>8}{m.block_cache_misses:>8}"
              f"{m.block_cache_hits:>6}{m.bytes_read:>12}"
              f"{m.bytes_decompressed:>15}{m.comparisons:>10}")
    mw, ms = e_waste.metrics, e_select.metrics
    print("savings from selective-first ordering:")
    print(f"  decompressed bytes : {mw.bytes_decompressed} -> "
          f"{ms.bytes_decompressed} "
          f"({1 - ms.bytes_decompressed / mw.bytes_decompressed:.0%} less)")
    print(f"  block reads        : {mw.blocks_touched} -> {ms.blocks_touched} "
          f"({1 - ms.blocks_touched / mw.blocks_touched:.0%} less)")
    print(f"  comparisons        : {mw.comparisons} -> {ms.comparisons} "
          f"({1 - ms.comparisons / mw.comparisons:.0%} less)")

    # --- 4b. Row-selective but block-uniform predicate ---------------------
    # status=shipped matches ~70 % of rows spread over every block, so no
    # whole block can be skipped: ordering saves comparisons/branches only.
    wasteful2 = And(Cmp("amount", ">", 0), Cmp("status", "=", 2))
    selective2 = And(Cmp("status", "=", 2), Cmp("amount", ">", 0))
    e2_waste = Engine(table)
    r2_waste = e2_waste.run(wasteful2)
    e2_select = Engine(table)
    r2_select = e2_select.run(selective2)
    assert r2_waste == r2_select
    print("\n4b. Row-selective but block-uniform filter (status=shipped, 70% rows)")
    print(header)
    for label, engine in (("amount>0 FIRST", e2_waste), ("status=shipped FIRST", e2_select)):
        m = engine.metrics
        print(f"{label:<40}{m.blocks_touched:>8}{m.block_cache_misses:>8}"
              f"{m.block_cache_hits:>6}{m.bytes_read:>12}"
              f"{m.bytes_decompressed:>15}{m.comparisons:>10}")
    print("  -> block counts unchanged (every block has a survivor);")
    print(f"     comparisons still drop {e2_waste.metrics.comparisons} -> "
          f"{e2_select.metrics.comparisons}: short-circuiting works per row")

    # --- 4c. OR shows the mirror image: TRUE-heavy first wins --------------
    bad_or = Or(Cmp("amount", ">", 10**9), Cmp("status", "=", 2))
    good_or = Or(Cmp("status", "=", 2), Cmp("amount", ">", 10**9))
    eb = Engine(table)
    rb = eb.run(bad_or)
    eg = Engine(table)
    rg = eg.run(good_or)
    assert rb == rg
    print("\n4c. OR: common-TRUE predicate first (status=shipped is TRUE 70%):")
    print(f"  rare-TRUE-first comparisons={eb.metrics.comparisons}  "
          f"common-TRUE-first comparisons={eg.metrics.comparisons}")


def show_cache_reuse(table) -> None:
    section("5. Decompressed blocks are cached and reused")
    engine = Engine(table)
    e1 = And(Cmp("status", "=", 2), Cmp("status", "!=", 3))
    engine.run(e1)
    m1 = engine.metrics
    print("query 1: two predicates on the same RLE column")
    print(f"  misses={m1.block_cache_misses}  hits={m1.block_cache_hits}  "
          f"touched={m1.blocks_touched}  (hits == misses: every block decoded once)")

    engine.run(Cmp("status", "=", 1))
    m2 = engine.metrics
    print("query 2 on the same engine (warm cache):")
    print(f"  misses={m2.block_cache_misses}  hits={m2.block_cache_hits}  "
          f"bytes newly decoded={m2.bytes_decompressed}")

    # Different selectivity on the second predicate still only touches the
    # blocks that contain survivors; cached blocks cost zero decode.
    expr = And(Cmp("status", "=", 2), Cmp("region", "=", 0))
    engine.run(expr)
    m3 = engine.metrics
    print("query 3: shipped AND region=0 (status blocks now all cached):")
    print(f"  misses={m3.block_cache_misses}  hits={m3.block_cache_hits}  "
          f"touched={m3.blocks_touched}")
    print(f"  cache holds {len(engine.cache)} decoded blocks "
          f"(evictions={engine.cache.evictions})")


def main() -> None:
    table = build_orders()
    show_footprint(table)
    show_three_valued_logic(table)
    show_mixed_block(table)
    show_ordering(table)
    show_cache_reuse(table)
    print("\nAll demonstrations finished.")


if __name__ == "__main__":
    main()
