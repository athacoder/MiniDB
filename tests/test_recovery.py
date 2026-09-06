"""Phase 7 acceptance: committed work survives a crash, uncommitted work never does."""
import os

import pytest

from minidb import MiniDBKV, encode_int_key
from minidb.wal.log_manager import LogManager
from minidb.wal.log_record import LogRecordType


def crash(kv: MiniDBKV) -> None:
    """Drop the engine the way SIGKILL would: file descriptors go away, dirty
    pages still in the buffer pool are lost, and only what the WAL forced to
    disk survives. Notably this does NOT flush anything."""
    os.close(kv.disk._fd)
    os.close(kv.log._fd)
    kv._closed = True
    kv.disk._closed = True
    kv.log._closed = True


def test_committed_data_survives_a_crash(tmp_path):
    path = str(tmp_path / "c.db")
    kv = MiniDBKV(path, frames=8)
    for i in range(50):
        kv.put(f"k{i:03d}".encode(), f"v{i}".encode())
    crash(kv)  # nothing was ever flushed by hand; only commits forced the log

    with MiniDBKV(path, frames=8) as kv2:
        assert len(kv2) == 50
        for i in range(50):
            assert kv2.get(f"k{i:03d}".encode()) == f"v{i}".encode()


def test_uncommitted_changes_are_rolled_back(tmp_path):
    path = str(tmp_path / "u.db")
    kv = MiniDBKV(path, frames=8)
    kv.put(b"committed", b"survives")

    txn = kv.begin()
    kv.put(b"uncommitted", b"must-vanish", txn=txn)
    kv.bpm.flush_all()  # steal policy: force the uncommitted page out to disk
    crash(kv)

    with MiniDBKV(path, frames=8) as kv2:
        assert kv2.get(b"committed") == b"survives"
        assert kv2.get(b"uncommitted") is None, "an uncommitted write leaked through"
        assert len(kv2) == 1


def test_partial_transaction_over_many_pages_is_fully_undone(tmp_path):
    path = str(tmp_path / "p.db")
    kv = MiniDBKV(path, frames=8)
    for i in range(200):
        kv.put(encode_int_key(i), b"before")

    txn = kv.begin()
    for i in range(200, 500):
        kv.put(encode_int_key(i), b"after", txn=txn)
    for i in range(0, 100):
        kv.put(encode_int_key(i), b"overwritten", txn=txn)
    kv.bpm.flush_all()
    crash(kv)

    with MiniDBKV(path, frames=8) as kv2:
        assert len(kv2) == 200
        for i in range(200):
            assert kv2.get(encode_int_key(i)) == b"before"
        for i in range(200, 500):
            assert kv2.get(encode_int_key(i)) is None


def test_explicit_abort_rolls_back_and_leaves_the_store_usable(tmp_path):
    with MiniDBKV(str(tmp_path / "a.db"), frames=16) as kv:
        kv.put(b"keep", b"1")
        txn = kv.begin()
        for i in range(100):
            kv.put(encode_int_key(i), b"gone", txn=txn)
        kv.abort(txn)

        assert kv.get(b"keep") == b"1"
        assert len(kv) == 1
        kv.put(b"after-abort", b"2")   # the store still works afterward
        assert kv.get(b"after-abort") == b"2"


def test_transaction_context_manager_commits_and_aborts(tmp_path):
    with MiniDBKV(str(tmp_path / "ctx.db")) as kv:
        with kv.transaction() as txn:
            kv.put(b"a", b"1", txn=txn)
            kv.put(b"b", b"2", txn=txn)
        assert len(kv) == 2

        with pytest.raises(RuntimeError):
            with kv.transaction() as txn:
                kv.put(b"c", b"3", txn=txn)
                raise RuntimeError("boom")
        assert kv.get(b"c") is None, "a failed transaction body must roll back"
        assert len(kv) == 2


def test_undo_writes_clrs(tmp_path):
    """CLRs are what make undo itself redoable after a second crash (§17)."""
    path = str(tmp_path / "clr.db")
    kv = MiniDBKV(path, frames=8)
    kv.put(b"x", b"1")
    txn = kv.begin()
    kv.put(b"y", b"2", txn=txn)
    kv.abort(txn)
    kv.close()

    with LogManager(path + ".wal") as log:
        records = list(log.read_records())
    clrs = [r for r in records if r.type is LogRecordType.CLR]
    assert clrs, "undo wrote no compensation records"
    assert all(r.txn_id == txn.txn_id for r in clrs)
    # Every CLR points past the record it just reversed, so a replay never redoes it.
    assert all(r.undo_next_lsn < r.lsn for r in clrs)


def test_a_crash_during_recovery_is_itself_recoverable(tmp_path):
    path = str(tmp_path / "r2.db")
    kv = MiniDBKV(path, frames=8)
    for i in range(100):
        kv.put(encode_int_key(i), b"committed")
    txn = kv.begin()
    for i in range(100, 200):
        kv.put(encode_int_key(i), b"loser", txn=txn)
    kv.bpm.flush_all()
    crash(kv)

    kv2 = MiniDBKV(path, frames=8)   # recovery pass 1
    crash(kv2)                        # killed again right after recovering

    with MiniDBKV(path, frames=8) as kv3:   # recovery pass 2 over its own CLRs
        assert len(kv3) == 100
        for i in range(100):
            assert kv3.get(encode_int_key(i)) == b"committed"
        for i in range(100, 200):
            assert kv3.get(encode_int_key(i)) is None


def test_recovery_is_a_no_op_on_a_cleanly_closed_store(tmp_path):
    path = str(tmp_path / "clean.db")
    with MiniDBKV(path) as kv:
        for i in range(20):
            kv.put(encode_int_key(i), b"v")

    with MiniDBKV(path) as kv2:
        summary = kv2.recovery.recover()
        assert summary["losers"] == []
        assert summary["undone"] == 0
        assert len(kv2) == 20
