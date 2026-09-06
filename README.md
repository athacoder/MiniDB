# MiniDB

A disk-backed relational database engine written from scratch in Python — no SQLite, no
ORM, no external database libraries. Every layer between "bytes on disk" and "SQL query
result" is implemented here, including the parts that are easy to skip and hard to get
right: write-ahead logging, ARIES-style crash recovery, and two-phase locking.

The core engine imports nothing outside the standard library.

```
SQL text  →  Lexer  →  Parser  →  Planner  →  Executor
                                                 ↓
                          Transactions (Strict 2PL + lock manager)
                                                 ↓
                    B+Tree index   ⇄   Heap file (slotted pages)
                                                 ↓
                                    Buffer pool (LRU, pinning)
                                        ↓                ↓
                                Disk manager      Write-ahead log
                                        ↓                ↓
                                        └──── disk ──────┘
```

## What works

| | Component | Notes |
|---|---|---|
| ✅ | **Disk manager** | 4 KB pages, positioned I/O, CRC32 torn-write detection, explicit `fsync` |
| ✅ | **Buffer pool** | Fixed frames, pinning, LRU eviction, WAL-before-page flush ordering |
| ✅ | **Slotted pages / heap file** | Variable-length records, tombstone deletes, stable RIDs |
| ✅ | **B+Tree index** | Variable-length byte keys, split/merge/redistribute, leaf chaining for range scans |
| ✅ | **Embedded KV store** | `get` / `put` / `delete` / ordered `scan` |
| ✅ | **Write-ahead log** | Physical logging of changed byte spans, LSN = log byte offset, force-at-commit |
| ✅ | **Crash recovery** | ARIES-lite: Analysis → Redo → Undo, with CLRs so recovery is itself recoverable |
| ✅ | **Transactions** | Strict 2PL, page-level locks, wait-for-graph deadlock detection |
| ✅ | **Catalog** | System table of schemas, null-bitmap record format, bootstrapped from page 0 |
| ✅ | **SQL** | `CREATE` / `DROP` / `SELECT` / `INSERT` / `UPDATE` / `DELETE`, `WHERE`, `JOIN`, `ORDER BY`, `LIMIT` |
| ✅ | **Planner** | Rule-based: index scan when the key column is constrained, else sequential |
| ✅ | **Executor** | Volcano/iterator model — `open()` / `next()` / `close()` per operator |
| ✅ | **CLI** | REPL with `.tables`, `.schema`, `.stats`, and `EXPLAIN` |

**149 tests**, including `hypothesis` property tests for B+Tree invariants and a crash
harness that kills a real OS process mid-workload.

## Quick start

```bash
git clone https://github.com/athacoder/MiniDB.git
cd MiniDB
pip install -e ".[dev]"
pytest
```

### SQL

```python
from minidb import Database

with Database("company.db") as db:
    db.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, salary FLOAT)")
    db.execute("INSERT INTO employees VALUES (1, 'ada', 120000), (2, 'grace', 135000)")

    result = db.execute("SELECT name, salary FROM employees WHERE salary > 125000")
    print(result.columns, result.rows)      # ['name', 'salary'] [['grace', 135000.0]]

    print(db.explain("SELECT * FROM employees WHERE id = 2"))
    # ProjectOp
    #   FilterOp
    #     IndexScanOp on employees (id = 2)
```

Group statements into one atomic unit:

```python
with db.transaction() as txn:
    db.execute("UPDATE employees SET salary = 130000 WHERE id = 1", txn=txn)
    db.execute("DELETE FROM employees WHERE id = 2", txn=txn)
# commits on exit; any exception rolls the whole thing back
```

### Key-value store

The storage engine is usable on its own, without the SQL layer:

```python
from minidb import MiniDBKV, encode_int_key

with MiniDBKV("store.db") as kv:
    kv.put(b"user:1", b"ada")
    kv.get(b"user:1")                                  # b'ada'
    list(kv.scan(b"user:", b"user:~"))                 # ordered range scan
```

### REPL

```bash
python -m minidb.cli company.db      # or just `minidb company.db` after installing
```

```
minidb> SELECT name, salary FROM employees ORDER BY salary DESC;
+-------+----------+
| name  | salary   |
+-------+----------+
| grace | 135000.0 |
| ada   | 120000.0 |
+-------+----------+
2 rows
```

## The crash demo

The claim this project actually rests on: kill the process outright, restart, lose nothing.

```bash
python scripts/crash_demo.py --seconds 3
```

A child process commits transactions in a loop. After each commit *returns*, it appends
that key to a witness file and `fsync`s it — so the witness is an independent record of
what the engine promised was durable, built outside the engine. It then opens one more
transaction, writes under it, forces those dirty pages to disk, and never commits. Then
it is killed with no chance to clean up.

```
killed the process after 3.0s of writes
  transactions it reported committed: 725

  recovery took                    130 ms
  committed transactions lost      0
  uncommitted data leaked through  no
  index/heap consistent            yes (725 rows walked)
  writable after recovery          yes

PASS - zero data loss, zero uncommitted leakage
```

## Benchmarks

```bash
python benchmarks/bench_throughput.py --n 10000
```

Single-threaded CPython, so the absolute numbers are unremarkable. The ratios are the
point:

| Measurement | Result | What it shows |
|---|---:|---|
| Random reads, 8 frames | 66% hit rate | The pool is too small to hold the working set |
| Random reads, 512 frames | 99.8% hit rate | The working set now fits |
| Durable INSERT, one txn per row | 268 rows/sec | Every commit pays an `fsync` |
| Durable INSERT, one txn total | 642 rows/sec | One `fsync` amortised over all of them |
| `WHERE id = ?` (index scan) | 2,602 queries/sec | O(log n) through the B+Tree |
| `WHERE name = ?` (sequential scan) | 30 queries/sec | O(n) through every heap page |

That last pair is the whole argument for indexes, measured rather than asserted: **87×**
on 4,000 rows, and the gap widens with table size.

## Testing

```bash
pytest                              # everything
pytest tests/test_bplus_tree.py     # hypothesis property tests
pytest tests/test_recovery.py       # simulated crashes
pytest tests/test_crash_injection.py  # real SIGKILL against a real process
```

The B+Tree is property-tested rather than example-tested: for any random sequence of
inserts and deletes, the tree must still return exactly the live keys in sorted order,
keep every leaf at the same depth, respect each subtree's key bounds, chain its leaves in
order, and hold every non-root node above minimum occupancy.

Concurrency is tested by named anomaly, not just "the final state looks right" — there is
a specific test for the dirty-read interleaving, one for the lost-update interleaving, and
one that builds a deadlock cycle and asserts it is broken rather than waited out.

## Known limitations

These are deliberate stopping points, not oversights:

- **One index per table** — the primary key. No secondary indexes, so a `WHERE` on any
  other column is a sequential scan.
- **Page-level locking.** Correct, and it is what makes physical undo sound, but two
  transactions touching different rows of the same page still conflict.
- **Nested-loop join only.** No hash or merge join, and no cost-based planning — the
  planner's rules are fixed if/else.
- **No aggregates** (`COUNT`, `SUM`, `GROUP BY`), no subqueries, no `ALTER TABLE`.
- **No free-page list.** Pages orphaned by a merge or a `DROP TABLE` are not reused.
- **No checkpointing**, so recovery scans the log from the beginning.
- **Results are materialised**, not streamed, so a result set never outlives its
  transaction.

See [`docs/DESIGN.md`](docs/DESIGN.md) for why each decision was made and what it would
take to lift it.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — how the layers fit together, and the on-disk formats
- [`docs/DESIGN.md`](docs/DESIGN.md) — the decisions, the tradeoffs, and the bugs that changed the design

## Requirements

Python 3.12+. The engine needs nothing else; `pytest` and `hypothesis` are for the tests.
