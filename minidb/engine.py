"""Phase 5 — the embedded key-value store, wiring Phases 1-4 into one API.

Layout on disk: page 0 is a fixed header page (the bootstrapping trick from
spec §9/Phase 9 — the engine has to find its own metadata before it knows
anything else) holding the root page ids of the heap file and the index.

    key --[B+Tree]--> RID --[HeapFile]--> value bytes
"""
import logging
import struct

from .config import DEFAULT_BUFFER_POOL_FRAMES, MAX_RECORD_SIZE
from .errors import StorageError
from .index.bplus_tree import BPlusTree
from .storage.buffer_pool import BufferPoolManager
from .storage.disk_manager import DiskManager
from .storage.heap_file import HeapFile
from .storage.page import HEADER_SIZE, PageType

logger = logging.getLogger("minidb.engine")

HEADER_PAGE_ID = 0
MAGIC = b"MDB1"
OFF_MAGIC = HEADER_SIZE       # 21
OFF_HEAP_ROOT = OFF_MAGIC + 4  # 25
OFF_INDEX_META = OFF_HEAP_ROOT + 4  # 29

MAX_VALUE_SIZE = MAX_RECORD_SIZE


class MiniDBKV:
    """A persistent, disk-backed ordered key-value store.

    Keys are byte strings ordered lexicographically (see
    ``minidb.index.bplus_tree.encode_int_key`` for storing integers in that
    order). Values are opaque bytes up to MAX_VALUE_SIZE.
    """

    def __init__(self, path: str, frames: int = DEFAULT_BUFFER_POOL_FRAMES):
        self.disk = DiskManager(path)
        self._closed = False
        try:
            self.bpm = BufferPoolManager(self.disk, num_frames=frames)
            if self.disk.num_pages == 0:
                heap_root, index_meta = self._bootstrap()
            else:
                heap_root, index_meta = self._read_header()
            self.heap = HeapFile(self.bpm, first_page_id=heap_root)
            self.index = BPlusTree(self.bpm, meta_page_id=index_meta)
        except Exception:
            self.disk.close()  # don't strand the file handle on a failed open
            self._closed = True
            raise

    def _bootstrap(self) -> tuple[int, int]:
        header = self.bpm.new_page()
        if header.page_id != HEADER_PAGE_ID:
            raise StorageError(f"header must be page {HEADER_PAGE_ID}, got {header.page_id}")
        header.page_type = PageType.CATALOG
        heap = HeapFile(self.bpm)
        index = BPlusTree(self.bpm)
        header.data[OFF_MAGIC:OFF_MAGIC + 4] = MAGIC
        struct.pack_into("<II", header.data, OFF_HEAP_ROOT, heap.first_page_id, index.meta_page_id)
        self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=True)
        logger.debug("bootstrapped: heap=%d index=%d", heap.first_page_id, index.meta_page_id)
        return heap.first_page_id, index.meta_page_id

    def _read_header(self) -> tuple[int, int]:
        header = self.bpm.fetch_page(HEADER_PAGE_ID)
        try:
            if bytes(header.data[OFF_MAGIC:OFF_MAGIC + 4]) != MAGIC:
                raise StorageError(f"{self.disk.path} is not a MiniDB file")
            return struct.unpack_from("<II", header.data, OFF_HEAP_ROOT)
        finally:
            self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=False)

    def get(self, key: bytes) -> bytes | None:
        rid = self.index.search(bytes(key))
        return None if rid is None else self.heap.get_record(rid)

    def put(self, key: bytes, value: bytes) -> None:
        """Insert or overwrite. Values are relocated, never patched in place,
        because a new value rarely has the old one's length."""
        if len(value) > MAX_VALUE_SIZE:
            raise StorageError(
                f"value of {len(value)} bytes exceeds MAX_VALUE_SIZE ({MAX_VALUE_SIZE})"
            )
        key = bytes(key)
        old_rid = self.index.search(key)
        new_rid = self.heap.insert_record(bytes(value))
        if old_rid is None:
            self.index.insert(key, new_rid)
        else:
            self.index.update(key, new_rid)
            self.heap.delete_record(old_rid)

    def delete(self, key: bytes) -> bool:
        """Returns False if the key was not present."""
        key = bytes(key)
        rid = self.index.search(key)
        if rid is None:
            return False
        self.index.delete(key)
        self.heap.delete_record(rid)
        return True

    def scan(self, start_key: bytes | None = None, end_key: bytes | None = None):
        """Ordered iteration over [start_key, end_key], both bounds inclusive."""
        for key, rid in self.index.range_scan(start_key, end_key):
            yield key, self.heap.get_record(rid)

    def __contains__(self, key: bytes) -> bool:
        return self.index.search(bytes(key)) is not None

    def __len__(self) -> int:
        return sum(1 for _ in self.index.range_scan())

    def flush(self) -> None:
        """Make everything written so far durable."""
        self.bpm.flush_all()
        self.disk.fsync()

    def close(self) -> None:
        if not self._closed:
            self.flush()
            self.disk.close()
            self._closed = True

    def __enter__(self) -> "MiniDBKV":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
