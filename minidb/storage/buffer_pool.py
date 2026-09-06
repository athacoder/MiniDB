"""Phase 2 — fixed-frame page cache with LRU eviction and the WAL flush hook."""
import logging
import threading
from collections import OrderedDict

from ..config import DEFAULT_BUFFER_POOL_FRAMES, PAGE_SIZE
from ..errors import BufferPoolFullError, PageNotFoundError
from .disk_manager import DiskManager
from .page import Page, blank_page_bytes

logger = logging.getLogger("minidb.storage")


def diff_span(before: bytes, after: bytes) -> tuple[int, bytes, bytes] | None:
    """The single byte range that changed, or None if nothing did.

    Logging just the changed span instead of both whole pages keeps UPDATE
    records small for a heap insert while staying a plain memcpy to redo/undo.
    """
    if before == after:
        return None
    lo = 0
    while before[lo] == after[lo]:
        lo += 1
    hi = len(before)
    while before[hi - 1] == after[hi - 1]:
        hi -= 1
    return lo, before[lo:hi], after[lo:hi]


class _Frame:
    # page_id is tracked here, not read back out of the page bytes: a physical
    # undo restores a page's content wholesale, including offset 0, so the
    # header's self-identifying field is not a trustworthy source of identity.
    __slots__ = ("page", "page_id", "pin_count", "is_dirty", "before_image")

    def __init__(self):
        self.page: Page | None = None
        self.page_id: int | None = None
        self.pin_count = 0
        self.is_dirty = False
        self.before_image: bytes | None = None


class BufferPoolManager:
    """Pages are pinned while in use and never evicted until every pinner releases them.

    All state is guarded by one lock: the GIL does not make "check the page table,
    then mutate it" atomic (spec §17).
    """

    def __init__(
        self,
        disk_manager: DiskManager,
        num_frames: int = DEFAULT_BUFFER_POOL_FRAMES,
        log_manager=None,
        lock_manager=None,
    ):
        if num_frames < 1:
            raise ValueError("buffer pool needs at least one frame")
        self.disk = disk_manager
        self.log_manager = log_manager    # wired in Phase 6; None until then
        self.lock_manager = lock_manager  # wired in Phase 8; None until then
        self._frames = [_Frame() for _ in range(num_frames)]
        self._page_table: dict[int, int] = {}
        self._free_frames = list(range(num_frames))
        self._lru: OrderedDict[int, None] = OrderedDict()  # evictable frames, oldest first
        self._lock = threading.RLock()
        self._local = threading.local()
        self.hits = 0      # served from cache
        self.misses = 0    # had to read the page off disk

    @property
    def num_frames(self) -> int:
        return len(self._frames)

    @property
    def current_txn(self):
        """The transaction whose page changes get logged on this thread, if any."""
        return getattr(self._local, "txn", None)

    @current_txn.setter
    def current_txn(self, txn) -> None:
        self._local.txn = txn

    @property
    def lock_mode(self):
        """Granularity this thread's transaction locks pages at; exclusive by default."""
        from ..txn.lock_manager import LockMode

        return getattr(self._local, "lock_mode", LockMode.EXCLUSIVE)

    @lock_mode.setter
    def lock_mode(self, mode) -> None:
        self._local.lock_mode = mode

    def _lock_page(self, page_id: int) -> None:
        """Take the page lock before the pool mutex — acquiring it can block."""
        txn = self.current_txn
        if txn is not None and self.lock_manager is not None:
            self.lock_manager.acquire(txn, page_id, self.lock_mode)

    def _log_update(self, frame: _Frame) -> None:
        """Emit the UPDATE record for a page a transaction just finished modifying.

        Called on the unpin that drops the pin count to zero, so one record covers
        the whole modification rather than one per byte poked.
        """
        txn = self.current_txn
        if self.log_manager is None or txn is None or frame.before_image is None:
            return
        span = diff_span(frame.before_image, bytes(frame.page.data))
        if span is None:
            return
        from ..wal.log_record import LogRecord, LogRecordType

        offset, before, after = span
        lsn = self.log_manager.append(
            LogRecord(
                type=LogRecordType.UPDATE,
                txn_id=txn.txn_id,
                prev_lsn=txn.last_lsn,
                page_id=frame.page_id,
                offset=offset,
                before=before,
                after=after,
            )
        )
        txn.last_lsn = lsn
        # pageLSN is set after the image was captured; redo restamps it from the
        # record's own LSN, so the two can never disagree.
        frame.page.page_lsn = lsn

    def _flush_frame(self, frame_id: int) -> None:
        """Write a dirty frame back. Caller holds the lock."""
        frame = self._frames[frame_id]
        if frame.page is None or not frame.is_dirty:
            return
        # WAL protocol invariant (spec §2/§6): the log record describing this change
        # must be durable before the data page it dirtied reaches disk.
        if self.log_manager is not None:
            self.log_manager.flush(frame.page.page_lsn)
        frame.page.update_checksum()
        self.disk.write_page(frame.page_id, frame.page.to_bytes())
        frame.is_dirty = False
        logger.debug("flushed page %d from frame %d", frame.page_id, frame_id)

    def _victim_frame(self) -> int:
        """Take a frame: a free one, else the least-recently-used unpinned one."""
        if self._free_frames:
            return self._free_frames.pop()
        if not self._lru:
            raise BufferPoolFullError(
                f"all {len(self._frames)} frames are pinned; cannot evict"
            )
        frame_id, _ = self._lru.popitem(last=False)
        frame = self._frames[frame_id]
        assert frame.pin_count == 0, "LRU handed back a pinned frame"
        self._flush_frame(frame_id)
        if frame.page_id is not None:
            logger.debug("evicting page %d from frame %d", frame.page_id, frame_id)
            del self._page_table[frame.page_id]
        frame.page = None
        frame.page_id = None
        frame.before_image = None
        return frame_id

    def fetch_page(self, page_id: int) -> Page:
        self._lock_page(page_id)
        with self._lock:
            frame_id = self._page_table.get(page_id)
            if frame_id is not None:
                self.hits += 1
                frame = self._frames[frame_id]
                if frame.pin_count == 0:
                    frame.before_image = bytes(frame.page.data)
                frame.pin_count += 1
                self._lru.pop(frame_id, None)
                return frame.page

            self.misses += 1
            frame_id = self._victim_frame()
            data = self.disk.read_page(page_id)
            frame = self._frames[frame_id]
            frame.page = Page(data=data)
            frame.page_id = page_id
            frame.pin_count = 1
            frame.is_dirty = False
            frame.before_image = bytes(data)
            self._page_table[page_id] = frame_id
            logger.debug("loaded page %d into frame %d", page_id, frame_id)
            return frame.page

    def new_page(self) -> Page:
        with self._lock:
            frame_id = self._victim_frame()
            page_id = self.disk.allocate_page()
            # Nobody else can hold a page that does not exist yet, so this cannot
            # block and is safe to take while the pool mutex is held.
            txn = self.current_txn
            if txn is not None and self.lock_manager is not None:
                self.lock_manager.acquire(txn, page_id)
            frame = self._frames[frame_id]
            frame.page = Page(data=blank_page_bytes(page_id))
            frame.page_id = page_id
            frame.pin_count = 1
            frame.is_dirty = True
            # Byte-identical to what allocate_page just wrote, so the diff covers
            # exactly what the caller changed and nothing it did not. Starting from
            # anything else would leave redo restoring only part of a fresh page.
            frame.before_image = bytes(frame.page.data)
            self._page_table[page_id] = frame_id
            return frame.page

    def unpin_page(self, page_id: int, is_dirty: bool) -> None:
        with self._lock:
            frame_id = self._page_table.get(page_id)
            if frame_id is None:
                raise PageNotFoundError(f"page {page_id} is not in the buffer pool")
            frame = self._frames[frame_id]
            if frame.pin_count == 0:
                raise PageNotFoundError(f"page {page_id} is already fully unpinned")
            frame.is_dirty = frame.is_dirty or is_dirty
            frame.pin_count -= 1
            if frame.pin_count == 0:
                if is_dirty:
                    self._log_update(frame)
                frame.before_image = None
                self._lru[frame_id] = None  # newest evictable candidate goes last
                self._lru.move_to_end(frame_id)

    def flush_page(self, page_id: int) -> None:
        with self._lock:
            frame_id = self._page_table.get(page_id)
            if frame_id is None:
                raise PageNotFoundError(f"page {page_id} is not in the buffer pool")
            self._flush_frame(frame_id)

    def flush_all(self) -> None:
        with self._lock:
            for frame_id in range(len(self._frames)):
                self._flush_frame(frame_id)

    def pin_count(self, page_id: int) -> int:
        """Test/debug helper."""
        with self._lock:
            frame_id = self._page_table.get(page_id)
            return 0 if frame_id is None else self._frames[frame_id].pin_count

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def reset_stats(self) -> None:
        self.hits = self.misses = 0

    def is_cached(self, page_id: int) -> bool:
        with self._lock:
            return page_id in self._page_table

    def close(self) -> None:
        self.flush_all()
        self.disk.fsync()
