"""Phase 2 — fixed-frame page cache with LRU eviction, plus the WAL and lock hooks."""
import logging
import threading
from collections import OrderedDict

from ..config import DEFAULT_BUFFER_POOL_FRAMES
from ..errors import BufferPoolFullError, PageNotFoundError, StorageError
from ..txn.lock_manager import LockMode
from ..wal.log_record import LogRecord, LogRecordType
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
    # XOR the pages as two big integers: the highest set bit is the first byte that
    # differs and the lowest is the last. Both are C-speed, where walking the bytes
    # in a Python loop was the single most expensive line on the write path.
    x = int.from_bytes(before, "big") ^ int.from_bytes(after, "big")
    size = len(before)
    lo = size - (x.bit_length() + 7) // 8
    hi = size - ((x & -x).bit_length() - 1) // 8
    return lo, before[lo:hi], after[lo:hi]


class _Frame:
    # page_id is tracked here, not read back out of the page bytes: a physical
    # undo restores a page's content wholesale, including offset 0, so the
    # header's self-identifying field is not a trustworthy source of identity.
    __slots__ = ("page", "page_id", "pin_count", "is_dirty")

    def __init__(self):
        self.page: Page | None = None
        self.page_id: int | None = None
        self.pin_count = 0
        self.is_dirty = False


class BufferPoolManager:
    """Pages are pinned while in use and never evicted until every pinner releases them.

    All state is guarded by one lock: the GIL does not make "check the page table,
    then mutate it" atomic (spec §17).

    Logging hook: while a thread runs a write transaction, the first pin it takes
    on a page snapshots that page, and its matching last unpin diffs against the
    snapshot and appends one UPDATE record. The heap file and the B+Tree never
    mention the WAL; every change they make is caught here.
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

    # --------------------------------------------------- per-thread context

    @property
    def current_txn(self):
        """The transaction this thread's page accesses belong to, if any."""
        return getattr(self._local, "txn", None)

    @current_txn.setter
    def current_txn(self, txn) -> None:
        self._local.txn = txn

    @property
    def lock_mode(self) -> LockMode:
        """How this thread's transaction locks pages: exclusive unless reading."""
        return getattr(self._local, "lock_mode", LockMode.EXCLUSIVE)

    @lock_mode.setter
    def lock_mode(self, mode: LockMode) -> None:
        self._local.lock_mode = mode

    def _windows(self) -> dict[int, list]:
        """This thread's open modification windows: page_id -> [before, depth, txn].

        Kept per thread rather than per frame. Another thread can hold a pin on the
        same page at the same moment — an unlocked reader, say — and a per-frame
        snapshot would be logged, or silently skipped, by whichever thread happened
        to drop the pin count to zero, under that thread's transaction.
        """
        windows = getattr(self._local, "windows", None)
        if windows is None:
            windows = self._local.windows = {}
        return windows

    # ------------------------------------------------------------ WAL hook

    def _open_window(self, frame: _Frame) -> None:
        txn = self.current_txn
        if self.log_manager is None or txn is None or self.lock_mode is not LockMode.EXCLUSIVE:
            return
        windows = self._windows()
        window = windows.get(frame.page_id)
        if window is None:
            windows[frame.page_id] = [bytes(frame.page.data), 1, txn]
        else:
            window[1] += 1

    def _close_window(self, frame: _Frame, is_dirty: bool) -> None:
        windows = self._windows()
        window = windows.get(frame.page_id)
        if window is None:
            if is_dirty and self.log_manager is not None and self.current_txn is not None:
                raise StorageError(
                    f"page {frame.page_id} was modified outside a write transaction, "
                    "so the change could not be logged"
                )
            return
        window[1] -= 1
        if window[1]:
            return
        del windows[frame.page_id]
        before, _depth, txn = window
        span = diff_span(before, bytes(frame.page.data))
        if span is None:
            return
        offset, old, new = span
        record = LogRecord(
            type=LogRecordType.UPDATE,
            txn_id=txn.txn_id,
            prev_lsn=txn.last_lsn,
            page_id=frame.page_id,
            offset=offset,
            before=old,
            after=new,
        )
        txn.last_lsn = self.log_manager.append(record)
        txn.undo_records.append(record)
        # pageLSN is set after the image was captured; redo restamps it from the
        # record's own LSN, so the two can never disagree.
        frame.page.page_lsn = txn.last_lsn
        frame.is_dirty = True

    # --------------------------------------------------------------- frames

    def _lock_page(self, page_id: int) -> None:
        """Take the page lock before the pool mutex — acquiring it can block."""
        txn = self.current_txn
        if txn is not None and self.lock_manager is not None:
            self.lock_manager.acquire(txn, page_id, self.lock_mode)

    def _flush_frame(self, frame_id: int) -> None:
        """Write a dirty, unpinned frame back. Caller holds the lock.

        A pinned page is skipped: it may be mid-modification, before the log
        record describing that modification exists. It is written once released.
        """
        frame = self._frames[frame_id]
        if frame.page is None or not frame.is_dirty or frame.pin_count:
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
        frame_id = next(iter(self._lru))
        self._flush_frame(frame_id)   # if this raises, the frame stays cached and evictable
        del self._lru[frame_id]
        frame = self._frames[frame_id]
        logger.debug("evicting page %d from frame %d", frame.page_id, frame_id)
        del self._page_table[frame.page_id]
        frame.page = frame.page_id = None
        frame.is_dirty = False
        return frame_id

    def fetch_page(self, page_id: int) -> Page:
        self._lock_page(page_id)
        with self._lock:
            frame_id = self._page_table.get(page_id)
            if frame_id is None:
                self.misses += 1
                data = self.disk.read_page(page_id)   # before taking a frame: a bad read leaks none
                frame_id = self._victim_frame()
                frame = self._frames[frame_id]
                frame.page, frame.page_id = Page(data=data), page_id
                frame.pin_count, frame.is_dirty = 0, False
                self._page_table[page_id] = frame_id
                logger.debug("loaded page %d into frame %d", page_id, frame_id)
            else:
                self.hits += 1
                frame = self._frames[frame_id]
            frame.pin_count += 1
            self._lru.pop(frame_id, None)
            self._open_window(frame)
            return frame.page

    def new_page(self) -> Page:
        with self._lock:
            frame_id = self._victim_frame()
            try:
                page_id = self.disk.allocate_page()
            except BaseException:
                self._free_frames.append(frame_id)
                raise
            # Nobody else can hold a page that did not exist a moment ago, so this
            # cannot block and is safe to take while the pool mutex is held.
            txn = self.current_txn
            if txn is not None and self.lock_manager is not None:
                self.lock_manager.acquire(txn, page_id)
            frame = self._frames[frame_id]
            # Byte-identical to what allocate_page just wrote, so the logged diff
            # covers exactly what the caller changes and nothing it did not.
            frame.page, frame.page_id = Page(data=blank_page_bytes(page_id)), page_id
            frame.pin_count, frame.is_dirty = 1, True
            self._page_table[page_id] = frame_id
            self._open_window(frame)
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
                self._lru[frame_id] = None  # newest evictable candidate goes last
                self._lru.move_to_end(frame_id)
            self._close_window(frame, is_dirty)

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

    def all_flushed(self) -> bool:
        """True when no cached page holds a change the data file lacks."""
        with self._lock:
            return not any(f.page is not None and f.is_dirty for f in self._frames)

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
