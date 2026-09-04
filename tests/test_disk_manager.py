import os
import random

import pytest

from minidb.config import PAGE_SIZE
from minidb.errors import CorruptPageError, PageNotFoundError
from minidb.storage.disk_manager import DiskManager
from minidb.storage.page import OFF_CHECKSUM, Page, compute_checksum


def _stored_form(raw: bytes) -> bytes:
    """What write_page actually persists: raw bytes with the checksum field filled in."""
    buf = bytearray(raw)
    buf[OFF_CHECKSUM:OFF_CHECKSUM + 4] = compute_checksum(buf).to_bytes(4, "little")
    return bytes(buf)


def test_pages_survive_restart_byte_identical(tmp_path):
    """Acceptance: 10,000 random pages, close the manager, reopen, read back identical."""
    path = str(tmp_path / "test.db")
    rng = random.Random(42)
    pages = [bytes(rng.getrandbits(8) for _ in range(PAGE_SIZE)) for _ in range(10_000)]

    dm = DiskManager(path)
    for i, data in enumerate(pages):
        assert dm.allocate_page() == i
        dm.write_page(i, data)
    dm.close()

    dm2 = DiskManager(path)
    assert dm2.num_pages == 10_000
    for i, data in enumerate(pages):
        assert dm2.read_page(i) == _stored_form(data), f"page {i} differs after restart"
    dm2.close()


def test_corrupted_page_raises_rather_than_returning_bad_data(tmp_path):
    """Acceptance: flip bytes on disk behind the manager's back; read must raise."""
    path = str(tmp_path / "corrupt.db")
    with DiskManager(path) as dm:
        dm.allocate_page()
        dm.allocate_page()
        dm.write_page(0, b"A" * PAGE_SIZE)
        dm.write_page(1, b"B" * PAGE_SIZE)

    with open(path, "r+b") as f:
        f.seek(PAGE_SIZE + 100)  # payload of page 1, past the checksum field
        f.write(b"\xff\xff\xff\xff")

    with DiskManager(path) as dm:
        assert dm.read_page(0) == _stored_form(b"A" * PAGE_SIZE)  # page 0 untouched
        with pytest.raises(CorruptPageError):
            dm.read_page(1)


def test_allocate_extends_file_and_blank_page_is_readable(tmp_path):
    path = str(tmp_path / "alloc.db")
    with DiskManager(path) as dm:
        assert dm.num_pages == 0
        for expected in range(5):
            assert dm.allocate_page() == expected
        assert os.path.getsize(path) == 5 * PAGE_SIZE
        blank = dm.read_page(3)  # freshly allocated pages must pass their own checksum
        assert Page(data=blank).page_id == 3


def test_read_out_of_range_raises(tmp_path):
    with DiskManager(str(tmp_path / "r.db")) as dm:
        dm.allocate_page()
        with pytest.raises(PageNotFoundError):
            dm.read_page(1)
        with pytest.raises(PageNotFoundError):
            dm.read_page(-1)


def test_wrong_size_write_rejected(tmp_path):
    with DiskManager(str(tmp_path / "w.db")) as dm:
        with pytest.raises(ValueError):
            dm.write_page(0, b"too short")


def test_checksum_covers_only_bytes_after_the_field(tmp_path):
    """A self-referential checksum would not verify; guard the §9.1 offset convention."""
    p = Page(page_id=7)
    p.data[100] = 0xAB
    p.update_checksum()
    assert p.verify_checksum()
    p.data[200] = 0xCD
    assert not p.verify_checksum()
