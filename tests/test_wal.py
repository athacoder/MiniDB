import os
import random
import threading

import pytest

from minidb.config import PAGE_SIZE
from minidb.errors import RecoveryError, StorageError
from minidb.storage.buffer_pool import BufferPoolManager, diff_span
from minidb.storage.disk_manager import DiskManager
from minidb.txn.lock_manager import LockMode
from minidb.txn.transaction import Transaction
from minidb.wal.log_manager import FIRST_LSN, LogManager
from minidb.wal.log_record import HEADER_SIZE, LogRecord, LogRecordType


def test_every_record_type_round_trips():
    records = [
        LogRecord(type=LogRecordType.BEGIN, txn_id=3),
        LogRecord(type=LogRecordType.COMMIT, txn_id=3, prev_lsn=99),
        LogRecord(type=LogRecordType.ABORT, txn_id=4, prev_lsn=12),
        LogRecord(type=LogRecordType.END, txn_id=4, prev_lsn=13),
        LogRecord(
            type=LogRecordType.UPDATE, txn_id=7, prev_lsn=40,
            page_id=12, offset=100, before=b"old!", after=b"new?",
        ),
        LogRecord(
            type=LogRecordType.CLR, txn_id=7, prev_lsn=41,
            page_id=12, offset=100, before=b"old!", undo_next_lsn=40,
        ),
        LogRecord(
            type=LogRecordType.CHECKPOINT,
            active_txns={1: 100, 2: 200}, dirty_pages={5: 50, 6: 60},
        ),
    ]
    for rec in records:
        back = LogRecord.unpack(rec.pack())
        for field in ("type", "txn_id", "prev_lsn", "page_id", "offset",
                      "before", "after", "undo_next_lsn", "active_txns", "dirty_pages"):
            assert getattr(back, field) == getattr(rec, field), f"{rec.type.name}.{field}"


def test_update_images_must_match_in_length():
    with pytest.raises(ValueError):
        LogRecord(type=LogRecordType.UPDATE, before=b"ab", after=b"abc").pack()


def test_lsn_is_the_byte_offset_of_the_record(tmp_path):
    with LogManager(str(tmp_path / "a.wal")) as log:
        first = log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=1))
        assert first == FIRST_LSN
        rec = LogRecord(type=LogRecordType.UPDATE, txn_id=1, page_id=0,
                        offset=0, before=b"x", after=b"y")
        second = log.append(rec)
        assert second == first + HEADER_SIZE   # BEGIN carries no payload
        assert log.end_lsn == second + len(rec.pack())


def test_records_survive_reopen_with_lsns_intact(tmp_path):
    path = str(tmp_path / "b.wal")
    with LogManager(path) as log:
        lsns = [log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=i)) for i in range(20)]
    with LogManager(path) as log:
        read = list(log.read_records())
        assert [r.lsn for r in read] == lsns
        assert [r.txn_id for r in read] == list(range(20))
        assert log.end_lsn == os.path.getsize(path)


def test_a_torn_trailing_record_stops_the_scan_cleanly(tmp_path):
    """Exactly what a crash mid-append leaves behind."""
    path = str(tmp_path / "torn.wal")
    with LogManager(path) as log:
        for i in range(5):
            log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=i))
    with open(path, "ab") as f:
        f.write(b"\x40\x00\x00\x00\x01")  # claims 64 bytes, only 5 present

    with LogManager(path) as log:
        assert [r.txn_id for r in log.read_records()] == [0, 1, 2, 3, 4]


def test_foreign_file_refused(tmp_path):
    path = tmp_path / "not.wal"
    path.write_bytes(b"garbage!")
    with pytest.raises(RecoveryError):
        LogManager(str(path))


def test_flush_is_skipped_when_the_lsn_is_already_durable(tmp_path):
    with LogManager(str(tmp_path / "c.wal")) as log:
        lsn = log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=1))
        assert log.flushed_upto == FIRST_LSN
        log.flush(lsn)
        durable = log.flushed_upto
        assert durable > lsn
        log.flush(lsn)  # no new data; must be a no-op
        assert log.flushed_upto == durable


def test_wal_record_is_durable_before_the_page_it_describes(tmp_path):
    """Acceptance: the Phase 2 hook, now actually enforced end to end."""
    order = []
    dm = DiskManager(str(tmp_path / "wal.db"))
    log = LogManager(str(tmp_path / "wal.wal"))
    bpm = BufferPoolManager(dm, num_frames=4, log_manager=log)

    real_flush, real_write = log.flush, dm.write_page
    log.flush = lambda upto=None: (order.append(("log_flush", upto)), real_flush(upto))[1]
    dm.write_page = lambda pid, data: (order.append(("page_write", pid)), real_write(pid, data))[1]

    bpm.current_txn = Transaction(txn_id=1)
    page = bpm.new_page()
    page.data[500:505] = b"hello"
    bpm.unpin_page(page.page_id, is_dirty=True)
    assert page.page_lsn > 0, "a dirtied page must carry the LSN of its log record"

    order.clear()
    bpm.flush_all()
    assert order and order[0][0] == "log_flush", "page reached disk before its log record"
    assert order[0][1] == page.page_lsn
    assert ("page_write", page.page_id) in order
    log.close()
    dm.close()


def test_update_records_carry_the_exact_changed_span(tmp_path):
    """Acceptance: every page change has a log record with correct before/after images."""
    dm = DiskManager(str(tmp_path / "d.db"))
    log = LogManager(str(tmp_path / "d.wal"))
    bpm = BufferPoolManager(dm, num_frames=4, log_manager=log)
    bpm.current_txn = Transaction(txn_id=9)

    page = bpm.new_page()
    bpm.unpin_page(page.page_id, is_dirty=True)
    page = bpm.fetch_page(page.page_id)
    page.data[1000:1004] = b"ABCD"
    bpm.unpin_page(page.page_id, is_dirty=True)

    updates = [r for r in log.read_records() if r.type is LogRecordType.UPDATE]
    last = updates[-1]
    assert last.page_id == page.page_id
    assert last.offset == 1000 and last.after == b"ABCD" and last.before == b"\x00\x00\x00\x00"
    log.close()
    dm.close()


def test_diff_span_finds_the_minimal_window():
    before = bytearray(PAGE_SIZE)
    after = bytearray(PAGE_SIZE)
    after[10:14] = b"abcd"
    assert diff_span(bytes(before), bytes(after)) == (10, b"\x00" * 4, b"abcd")
    assert diff_span(bytes(before), bytes(before)) is None


def test_diff_span_agrees_with_a_byte_by_byte_scan():
    def naive(before, after):
        changed = [i for i in range(len(before)) if before[i] != after[i]]
        if not changed:
            return None
        lo, hi = changed[0], changed[-1] + 1
        return lo, before[lo:hi], after[lo:hi]

    rng = random.Random(3)
    for _ in range(200):
        before = bytearray(rng.randbytes(PAGE_SIZE) if rng.random() < 0.5 else bytes(PAGE_SIZE))
        after = bytearray(before)
        for _ in range(rng.randrange(4)):
            after[rng.choice([0, PAGE_SIZE - 1, rng.randrange(PAGE_SIZE)])] ^= rng.randrange(1, 256)
        assert diff_span(bytes(before), bytes(after)) == naive(bytes(before), bytes(after))


# --------------------------------------------------------------- torn tails

def test_a_garbage_tail_is_cut_so_records_written_after_it_stay_reachable(tmp_path):
    path = str(tmp_path / "tail.wal")
    with LogManager(path) as log:
        for i in range(3):
            log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=i))
    with open(path, "ab") as f:
        f.write(b"\xff\x00\x00\x00\x01garbage")   # what a crash mid-append leaves

    with LogManager(path) as log:
        for i in range(3, 5):
            log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=i))
    with LogManager(path) as log:
        assert [r.txn_id for r in log.read_records()] == [0, 1, 2, 3, 4]


def test_a_record_whose_bytes_changed_fails_its_checksum(tmp_path):
    path = str(tmp_path / "crc.wal")
    with LogManager(path) as log:
        log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=1))
        last = log.append(LogRecord(type=LogRecordType.UPDATE, txn_id=1, page_id=3,
                                    offset=40, before=b"aaaa", after=b"bbbb"))
    with open(path, "r+b") as f:
        f.seek(last + HEADER_SIZE + 10)            # inside the payload; length untouched
        f.write(b"\x00")

    with LogManager(path) as log:
        assert [r.type for r in log.read_records()] == [LogRecordType.BEGIN]
    assert os.path.getsize(path) == last, "the corrupt record was not cut off"


def test_clean_truncation_empties_the_log_but_lsns_keep_increasing(tmp_path):
    path = str(tmp_path / "trunc.wal")
    log = LogManager(path)
    for i in range(10):
        log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=i))
    end = log.end_lsn
    log.close(truncate=True)
    assert os.path.getsize(path) == FIRST_LSN

    with LogManager(path) as log:
        assert not log.has_records
        # Pages still carry LSNs from before the truncation; new ones must exceed them.
        assert log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=99)) == end
    with LogManager(path) as log:
        assert [(r.txn_id, r.lsn) for r in log.read_records()] == [(99, end)]


def test_a_truncation_that_never_finished_is_ignored(tmp_path):
    path = str(tmp_path / "half.wal")
    with LogManager(path) as log:
        log.append(LogRecord(type=LogRecordType.BEGIN, txn_id=7))
    with open(path + ".tmp", "wb") as f:
        f.write(b"half-written replacement")
    with LogManager(path) as log:
        assert [r.txn_id for r in log.read_records()] == [7]
    assert not os.path.exists(path + ".tmp")


# -------------------------------------------------- logging per transaction

def _logged_pool(tmp_path, frames=4):
    dm = DiskManager(str(tmp_path / "pool.db"))
    log = LogManager(str(tmp_path / "pool.wal"))
    return BufferPoolManager(dm, num_frames=frames, log_manager=log), log, dm


def test_a_change_made_under_a_nested_pin_is_still_logged(tmp_path):
    bpm, log, dm = _logged_pool(tmp_path)
    bpm.current_txn = Transaction(txn_id=1)
    page_id = bpm.new_page().page_id
    bpm.unpin_page(page_id, is_dirty=True)

    outer = bpm.fetch_page(page_id)
    bpm.fetch_page(page_id)
    outer.data[900] = 7
    bpm.unpin_page(page_id, is_dirty=True)     # the inner pin knows it wrote
    bpm.unpin_page(page_id, is_dirty=False)    # the outer, last one does not

    last = [r for r in log.read_records() if r.type is LogRecordType.UPDATE][-1]
    assert (last.offset, last.after) == (900, b"\x07")
    log.close()
    dm.close()


def test_an_unlocked_reader_on_another_thread_cannot_swallow_a_writers_record(tmp_path):
    bpm, log, dm = _logged_pool(tmp_path)
    page_id = bpm.new_page().page_id
    bpm.unpin_page(page_id, is_dirty=True)
    reader_pinned, writer_done = threading.Event(), threading.Event()

    def reader():
        bpm.fetch_page(page_id)
        reader_pinned.set()
        writer_done.wait(5)
        bpm.unpin_page(page_id, is_dirty=False)   # the pin count reaches zero here

    thread = threading.Thread(target=reader)
    thread.start()
    assert reader_pinned.wait(5)
    bpm.current_txn = Transaction(txn_id=1)
    page = bpm.fetch_page(page_id)
    page.data[900] = 7
    bpm.unpin_page(page_id, is_dirty=True)
    writer_done.set()
    thread.join(5)

    updates = [r for r in log.read_records() if r.type is LogRecordType.UPDATE]
    assert updates and updates[-1].after == b"\x07", "the writer's change went unlogged"
    log.close()
    dm.close()


def test_flush_all_skips_a_page_that_is_still_pinned(tmp_path):
    """A pinned page may be mid-change, before its log record exists."""
    bpm, log, dm = _logged_pool(tmp_path)
    bpm.current_txn = Transaction(txn_id=1)
    page_id = bpm.new_page().page_id
    bpm.unpin_page(page_id, is_dirty=True)       # dirty, not yet flushed

    page = bpm.fetch_page(page_id)
    page.data[900] = 7
    bpm.flush_all()
    assert dm.read_page(page_id)[900] == 0, "an unlogged, half-made change reached disk"
    bpm.unpin_page(page_id, is_dirty=True)
    bpm.flush_all()
    assert dm.read_page(page_id)[900] == 7
    log.close()
    dm.close()


def test_changing_a_page_while_reading_is_refused(tmp_path):
    bpm, log, dm = _logged_pool(tmp_path)
    page_id = bpm.new_page().page_id
    bpm.unpin_page(page_id, is_dirty=True)
    bpm.current_txn, bpm.lock_mode = Transaction(txn_id=1), LockMode.SHARED
    bpm.fetch_page(page_id).data[900] = 7
    with pytest.raises(StorageError, match="outside a write transaction"):
        bpm.unpin_page(page_id, is_dirty=True)
    log.close()
    dm.close()
