"""Phase 1 — treat a file on disk as an array of fixed-size pages."""
import logging
import os
import threading

from ..config import PAGE_SIZE
from ..errors import CorruptPageError, PageNotFoundError
from .page import blank_page_bytes, compute_checksum, OFF_CHECKSUM

logger = logging.getLogger("minidb.storage")


class DiskManager:
    """Positioned page I/O with CRC32 torn-write detection.

    fsync is never implicit: callers (the WAL, checkpointing) decide when
    durability is required. A write_page alone reaches the OS, not the platter.
    """

    def __init__(self, path: str):
        self.path = path
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags, 0o644)
        # ponytail: one file lock instead of pread/pwrite (absent on Windows);
        # swap in os.pread/os.pwrite per-platform if I/O parallelism ever matters.
        self._lock = threading.Lock()
        size = os.fstat(self._fd).st_size
        if size % PAGE_SIZE:
            # Only allocate_page changes the file's length, so a partial trailing
            # page is an extension the crash cut short. It held nothing but zeros;
            # if the log refers to it, recovery allocates it again.
            whole = size - size % PAGE_SIZE
            logger.warning("%s: dropping %d bytes of a torn page extension", path, size - whole)
            os.ftruncate(self._fd, whole)
            os.fsync(self._fd)
            size = whole
        self._num_pages = size // PAGE_SIZE
        self._closed = False

    @property
    def num_pages(self) -> int:
        return self._num_pages

    def _read_at(self, offset: int, size: int) -> bytes:
        with self._lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            buf = b""
            while len(buf) < size:
                chunk = os.read(self._fd, size - len(buf))
                if not chunk:
                    break
                buf += chunk
            return buf

    def _write_at(self, offset: int, data: bytes) -> None:
        with self._lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            written = 0
            while written < len(data):
                written += os.write(self._fd, data[written:])

    def read_page(self, page_id: int) -> bytes:
        if page_id < 0 or page_id >= self._num_pages:
            raise PageNotFoundError(
                f"page {page_id} out of range (file has {self._num_pages} pages)"
            )
        data = self._read_at(page_id * PAGE_SIZE, PAGE_SIZE)
        if len(data) != PAGE_SIZE:
            raise CorruptPageError(f"page {page_id}: short read ({len(data)} bytes)")
        stored = int.from_bytes(data[OFF_CHECKSUM:OFF_CHECKSUM + 4], "little")
        actual = compute_checksum(data)
        if stored != actual:
            raise CorruptPageError(
                f"page {page_id}: checksum mismatch (stored {stored:#010x}, "
                f"computed {actual:#010x}) — torn write or corruption"
            )
        logger.debug("read_page %d", page_id)
        return data

    def write_page(self, page_id: int, data: bytes) -> None:
        if len(data) != PAGE_SIZE:
            raise ValueError(f"page must be {PAGE_SIZE} bytes, got {len(data)}")
        if page_id < 0:
            raise PageNotFoundError(f"negative page id {page_id}")
        buf = bytearray(data)
        buf[OFF_CHECKSUM:OFF_CHECKSUM + 4] = compute_checksum(buf).to_bytes(4, "little")
        self._write_at(page_id * PAGE_SIZE, bytes(buf))
        if page_id >= self._num_pages:
            self._num_pages = page_id + 1
        logger.debug("write_page %d", page_id)

    def allocate_page(self) -> int:
        """Extend the file by one zeroed, correctly-checksummed page."""
        with self._lock:
            page_id = self._num_pages
            self._num_pages += 1
        self._write_at(page_id * PAGE_SIZE, blank_page_bytes(page_id))
        logger.debug("allocate_page %d", page_id)
        return page_id

    def fsync(self) -> None:
        with self._lock:
            os.fsync(self._fd)

    def close(self) -> None:
        if not self._closed:
            self.fsync()
            os.close(self._fd)
            self._closed = True

    def __enter__(self) -> "DiskManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
