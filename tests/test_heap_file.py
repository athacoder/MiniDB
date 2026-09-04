import pytest

from minidb.config import MAX_RECORD_SIZE
from minidb.errors import PageFullError, PageNotFoundError
from minidb.storage.buffer_pool import BufferPoolManager
from minidb.storage.disk_manager import DiskManager
from minidb.storage.heap_file import HeapFile


@pytest.fixture
def heap(tmp_path):
    dm = DiskManager(str(tmp_path / "heap.db"))
    bpm = BufferPoolManager(dm, num_frames=16)
    yield HeapFile(bpm)
    dm.close()


def test_pages_are_allocated_automatically_when_one_fills(heap):
    """Acceptance: insert until a page fills; a new page must appear without asking."""
    rids = [heap.insert_record(b"x" * 500 + i.to_bytes(4, "little")) for i in range(50)]
    assert len({page_id for page_id, _ in rids}) > 1, "never spilled to a second page"
    for i, rid in enumerate(rids):
        assert heap.get_record(rid) == b"x" * 500 + i.to_bytes(4, "little")


def test_tombstones_are_skipped_by_scan_and_rids_stay_stable(heap):
    """Acceptance: delete some records; scan skips them, surviving RIDs still resolve."""
    rids = [heap.insert_record(f"row-{i}".encode()) for i in range(30)]
    deleted = set(rids[::3])
    for rid in deleted:
        heap.delete_record(rid)

    scanned = dict(heap.scan())
    assert set(scanned) == set(rids) - deleted
    for rid in rids:
        if rid in deleted:
            with pytest.raises(PageNotFoundError):
                heap.get_record(rid)
        else:
            assert heap.get_record(rid) == scanned[rid]


def test_variable_length_records_round_trip(heap):
    payloads = [b"", b"a", b"z" * 17, b"mixed \x00\xff bytes", b"q" * MAX_RECORD_SIZE]
    rids = [heap.insert_record(p) for p in payloads]
    assert [heap.get_record(r) for r in rids] == payloads


def test_oversized_record_rejected(heap):
    with pytest.raises(PageFullError):
        heap.insert_record(b"x" * (MAX_RECORD_SIZE + 1))


def test_double_delete_raises(heap):
    rid = heap.insert_record(b"once")
    heap.delete_record(rid)
    with pytest.raises(PageNotFoundError):
        heap.delete_record(rid)


def test_records_survive_reopen(tmp_path):
    path = str(tmp_path / "persist.db")
    dm = DiskManager(path)
    bpm = BufferPoolManager(dm, num_frames=8)
    heap = HeapFile(bpm)
    first = heap.first_page_id
    rids = [heap.insert_record(f"durable-{i}".encode()) for i in range(200)]
    heap.delete_record(rids[7])
    bpm.close()
    dm.close()

    dm2 = DiskManager(path)
    bpm2 = BufferPoolManager(dm2, num_frames=8)
    heap2 = HeapFile(bpm2, first_page_id=first)
    assert dict(heap2.scan()) == {
        rid: f"durable-{i}".encode() for i, rid in enumerate(rids) if i != 7
    }
    dm2.close()
