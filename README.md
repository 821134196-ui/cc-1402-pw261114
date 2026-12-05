# Columnar processor with short-circuit evaluation

A stdlib-only Python implementation of a columnar query processor that evaluates
boolean expressions over **real compressed blocks** and **nullable columns**,
with **row-level short-circuiting** driven by an active-set algorithm and a
**reusable LRU block cache**.

## What it demonstrates

1. **Short-circuit column reads.** Each query carries an *active set* — rows
   whose result is not yet decided. A later ("heavy") column is read only for
   the blocks and rows that can still change the result.
   - `AND`: a `FALSE` row is final; `TRUE`/`NULL` rows continue
     (`TRUE AND NULL == NULL`).
   - `OR`: a `TRUE` row is final; `FALSE`/`NULL` rows continue
     (`FALSE OR NULL == NULL`).
   - `NOT` never reads a column.
2. **Real compressed blocks.** Three byte-level codecs for int64 payloads —
   raw, run-length (RLE), dictionary — each with a null bitmap and a
   self-describing block header. `auto` mode picks the smallest real encoding
   per block, so one column can mix codecs.
3. **Three-valued logic (SQL/Kleene).** `TRUE` / `FALSE` / `NULL` with correct
   dominance rules; `WHERE` passes only `TRUE` rows.
4. **Reusable decompression.** Every decoded block goes through an LRU
   `BlockCache` keyed by `(column, block index)`: a block is decompressed at
   most once and reused by later predicates and later queries on the same
   engine.
5. **Ordering cost analysis.** Swapping predicate order never changes the
   answer but changes block reads, decompressed bytes, and comparisons. The
   engine measures all of them.

## Layout

```
columnar/
  tri.py       Tri enum and AND/OR/NOT truth tables
  codecs.py    raw / RLE / dictionary byte codecs, best_codec()
  blocks.py    CompressedBlock (serialization), DecodedBlock, BlockCache (LRU)
  columns.py   Column = ordered blocks; build_column()
  table.py     Table = named columns; build_table()
  expr.py      Cmp / And / Or / Not AST + row-wise reference semantics
  engine.py    active-set short-circuit engine + Metrics
tests/         24 unittest cases (codecs, truth tables, oracle checks,
               short-circuit, mixed blocks, cache reuse, ordering)
demo/
  benchmark.py end-to-end demonstration on 4,096 rows of compressed data
```

## Run it

```bash
python3 -m unittest discover -s tests -v   # 24 tests
python3 -m demo.benchmark                  # footprint, TVL, ordering, cache
```

## How the engine works

`Engine._eval(expr, active)` returns the tri-state values for the active rows
plus the rows that remain undecided. At a leaf (`Cmp`), active rows are grouped
by block; blocks containing no active row are never opened, and opened blocks
are fetched through the cache. At `AND`/`OR` nodes the active set is filtered
to the rows the right operand can still influence, so work shrinks as the
expression is evaluated left to right.

Because blocks are whole storage units, skipping is coarse at the block level
(a block with even one survivor is fully decoded) but precise at the row level
inside a decoded block: only survivor rows pay for comparisons, and a
decompressed block serving two of its four rows is the normal mixed case
(see `tests/test_short_circuit.py::test_mixed_block_contains_both_read_and_skipped_rows`).

## Measured behavior (from `demo/benchmark.py`)

- A block-clustered selective predicate placed first skips whole blocks of the
  heavy raw column: **38% fewer decompressed bytes, block reads, and
  comparisons** with identical results.
- A row-selective but block-uniform predicate (matches in every block) cannot
  skip blocks, so ordering saves only comparisons/branches.
- `OR` shows the mirror image: placing the commonly-`TRUE` predicate first
  minimizes work.
- Two predicates over one column decode each block once (misses == hits); a
  warm-cache rerun decodes zero bytes.

## Cost counters (`engine.metrics`)

| counter | meaning |
|---|---|
| `blocks_touched` | block read requests (hits + misses) |
| `block_cache_hits` / `block_cache_misses` | served from cache vs. decoded |
| `bytes_read` | compressed bytes of miss blocks (real I/O) |
| `bytes_decompressed` | uncompressed bytes produced by misses |
| `comparisons` | leaf comparisons actually evaluated (branch cost proxy) |
| `column_reads` | how many predicates touched each column |
