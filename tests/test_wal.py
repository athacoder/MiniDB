import os

import pytest

from minidb.config import PAGE_SIZE
from minidb.errors import RecoveryError
from minidb.storage.buffer_pool import BufferPoolManager, diff_span
from minidb.storage.disk_manager import DiskManager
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
