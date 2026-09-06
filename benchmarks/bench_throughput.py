"""Throughput numbers, so claims about this engine are concrete rather than vague.

    python benchmarks/bench_throughput.py
    python benchmarks/bench_throughput.py --n 20000

Nothing here is a competitive benchmark — it is a single-threaded Python engine.
The point is the *shape* of the numbers: what the buffer pool buys, what
force-at-commit costs, and how an index scan compares to reading every row.
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minidb import Database, MiniDBKV, encode_int_key  # noqa: E402


class timer:
    def __init__(self, label: str, count: int):
        self.label, self.count = label, count

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        elapsed = time.perf_counter() - self.start
        rate = self.count / elapsed if elapsed else float("inf")
        print(f"  {self.label:<44} {rate:>10,.0f} ops/sec   ({elapsed:.2f}s)")


def bench_kv(tmp: Path, n: int) -> None:
    print(f"\nKey-value store, {n:,} operations")

    with MiniDBKV(str(tmp / "sync.db"), sync_on_commit=True) as kv:
        with timer("put, fsync per commit (durable)", n // 10):
            for i in range(n // 10):
                kv.put(encode_int_key(i), b"v" * 64)

    with MiniDBKV(str(tmp / "nosync.db"), sync_on_commit=False) as kv:
        with timer("put, no fsync (what the fsync costs)", n):
            for i in range(n):
                kv.put(encode_int_key(i), b"v" * 64)
        kv.flush()
        with timer("get, warm cache", n):
            for i in range(n):
                kv.get(encode_int_key(i))
        print(f"  {'buffer pool hit rate':<44} {kv.bpm.hit_rate:>10.1%}")

        with timer("ordered scan of everything", n):
            count = sum(1 for _ in kv.scan())
        assert count == n


def bench_buffer_pool(tmp: Path, n: int) -> None:
    """The same read workload against pools too small, and big enough, to hold it."""
    print(f"\nWhat the buffer pool buys: {n:,} random reads over {n:,} keys")
    source = tmp / "pool.db"
    with MiniDBKV(str(source), sync_on_commit=False) as kv:
        for i in range(n):
            kv.put(encode_int_key(i), b"v" * 200)

    for frames in (8, 64, 512, 4096):
        target = tmp / f"pool{frames}.db"
        shutil.copy(source, target)
        with MiniDBKV(str(target), frames=frames, sync_on_commit=False) as kv:
            kv.bpm.reset_stats()
            start = time.perf_counter()
            for i in range(n):
                kv.get(encode_int_key((i * 7919) % n))   # scattered, not sequential
            elapsed = time.perf_counter() - start
            print(f"  {frames:>5} frames ({frames * 4 // 1024:>5} MB)   "
                  f"{n / elapsed:>10,.0f} reads/sec   hit rate {kv.bpm.hit_rate:>6.1%}")


COLUMNS = "(id INTEGER PRIMARY KEY, name TEXT, score FLOAT)"


def bench_commit_grouping(tmp: Path, n: int) -> None:
    """Durable inserts, one transaction per row versus one for all of them.

    Both fill an equally empty table, so the only difference is how many times
    the commit record has to be forced to disk.
    """
    print(f"\nWhat force-at-commit costs: {n:,} durable INSERTs")
    rows = max(200, n // 10)   # every one of these pays an fsync

    with Database(str(tmp / "per_row.db"), sync_on_commit=True) as db:
        db.execute(f"CREATE TABLE t {COLUMNS}")
        with timer("one transaction per row (fsync each)", rows):
            for i in range(rows):
                db.execute(f"INSERT INTO t VALUES ({i}, 'name-{i}', {i * 1.5})")

    with Database(str(tmp / "grouped.db"), sync_on_commit=True) as db:
        db.execute(f"CREATE TABLE t {COLUMNS}")
        with timer("all rows in one transaction (one fsync)", rows):
            with db.transaction() as txn:
                for i in range(rows):
                    db.execute(f"INSERT INTO t VALUES ({i}, 'name-{i}', {i * 1.5})", txn=txn)


def bench_sql(tmp: Path, n: int) -> None:
    print(f"\nSQL layer, {n:,} rows")
    with Database(str(tmp / "sql.db"), sync_on_commit=False) as db:
        db.execute(f"CREATE TABLE t {COLUMNS}")

        with timer("INSERT", n):
            for i in range(n):
                db.execute(f"INSERT INTO t VALUES ({i}, 'name-{i}', {i * 1.5})")

        with timer("SELECT by primary key (index scan)", n):
            for i in range(n):
                db.execute(f"SELECT name FROM t WHERE id = {i}")

        probes = max(1, n // 100)
        with timer("SELECT by non-key column (sequential scan)", probes):
            for i in range(probes):
                db.execute(f"SELECT id FROM t WHERE name = 'name-{i}'")

        with timer("SELECT * (full scan of every row)", n):
            rows = db.execute("SELECT * FROM t").rowcount
        assert rows == n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10_000, help="rows per benchmark")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        bench_kv(tmp, args.n)
        bench_buffer_pool(tmp, args.n)
        bench_commit_grouping(tmp, args.n)
        bench_sql(tmp, args.n)
    print("\nSingle-threaded CPython; numbers are for comparison against each other.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
