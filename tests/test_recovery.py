"""Phase 7 acceptance: committed work survives a crash, uncommitted work never does."""
import os

import pytest

from minidb import MiniDBKV, encode_int_key
from minidb.wal.log_manager import FIRST_LSN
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
    records = list(kv.log.read_records())   # before close(), which truncates the log
    kv.close()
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


def test_commits_after_a_torn_log_tail_are_still_recovered(tmp_path):
    path = str(tmp_path / "torn.db")
    with MiniDBKV(path) as kv:
        kv.put(b"before", b"1")
    with open(path + ".wal", "ab") as f:
        f.write(b"\xff\x00\x00\x00\x01")      # a torn record
    kv = MiniDBKV(path)
    kv.put(b"after", b"2")
    crash(kv)

    with MiniDBKV(path) as kv2:
        assert kv2.get(b"before") == b"1"
        assert kv2.get(b"after") == b"2", "a commit written after the torn tail was lost"


def test_clean_close_truncates_the_log_and_later_crashes_still_recover(tmp_path):
    """LSNs have to keep climbing across the truncation: pages flushed before it
    carry high page_lsns, and redo skips any record whose LSN does not exceed them."""
    path = str(tmp_path / "trunc.db")
    with MiniDBKV(path) as kv:
        for i in range(100):
            kv.put(encode_int_key(i), b"first")
    assert os.path.getsize(path + ".wal") == FIRST_LSN

    kv = MiniDBKV(path)
    for i in range(100):
        kv.put(encode_int_key(i), b"second")
    crash(kv)

    with MiniDBKV(path) as kv2:
        assert all(kv2.get(encode_int_key(i)) == b"second" for i in range(100))


def test_rows_added_after_an_aborted_page_append_are_still_scanned(tmp_path):
    with MiniDBKV(str(tmp_path / "grow.db"), frames=16) as kv:
        txn = kv.begin()
        for i in range(12):
            kv.put(encode_int_key(i), b"x" * 900, txn=txn)   # spills onto new heap pages
        kv.abort(txn)
        kv.put(b"after", b"visible")
        assert [value for _rid, value in kv.heap.scan()] == [b"visible"], \
            "the row went into a page that the rolled-back append had unlinked"


def test_abort_does_not_reread_the_log(tmp_path, monkeypatch):
    with MiniDBKV(str(tmp_path / "abort.db")) as kv:
        kv.put(b"keep", b"1")
        txn = kv.begin()
        kv.put(b"gone", b"2", txn=txn)

        def refuse():
            raise AssertionError("abort read the whole log")

        monkeypatch.setattr(kv.log, "read_records", refuse)
        kv.abort(txn)
        monkeypatch.undo()
        assert kv.get(b"gone") is None
        assert kv.get(b"keep") == b"1"


def test_a_failure_while_creating_the_file_leaves_it_openable(tmp_path, monkeypatch):
    path = str(tmp_path / "boot.db")

    def explode(self):
        raise RuntimeError("died during bootstrap")

    monkeypatch.setattr(MiniDBKV, "_bootstrap", explode)
    with pytest.raises(RuntimeError):
        MiniDBKV(path)
    monkeypatch.undo()

    with MiniDBKV(path) as kv:
        kv.put(b"a", b"1")
    with MiniDBKV(path) as kv:
        assert kv.get(b"a") == b"1"


def test_a_torn_page_extension_does_not_make_the_file_unopenable(tmp_path):
    path = str(tmp_path / "ext.db")
    with MiniDBKV(path) as kv:
        kv.put(b"a", b"1")
    with open(path, "ab") as f:
        f.write(b"\x00" * 100)                  # part of an allocation
    with MiniDBKV(path) as kv:
        assert kv.get(b"a") == b"1"
        kv.put(b"b", b"2")
        assert kv.get(b"b") == b"2"


def test_a_refused_open_releases_both_files(tmp_path):
    from minidb import Database
    from minidb.errors import StorageError

    path = str(tmp_path / "kind.db")
    with MiniDBKV(path) as kv:
        kv.put(b"a", b"1")
    with pytest.raises(StorageError):
        Database(path)
    os.remove(path)            # Windows refuses both while a handle is still open
    os.remove(path + ".wal")


def test_transaction_ids_are_not_reused_after_a_crash(tmp_path):
    path = str(tmp_path / "ids.db")
    kv = MiniDBKV(path)
    txn = kv.begin()
    kv.put(b"x", b"y", txn=txn)
    kv.commit(txn)
    crash(kv)
    with MiniDBKV(path) as kv2:
        later = kv2.begin()
        assert later.txn_id > txn.txn_id
        kv2.abort(later)
