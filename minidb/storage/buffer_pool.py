"""Phase 2 — fixed-frame page cache with LRU eviction and the WAL flush hook."""
import logging
import threading
from collections import OrderedDict

from ..config import DEFAULT_BUFFER_POOL_FRAMES
from ..errors import BufferPoolFullError, PageNotFoundError
from .disk_manager import DiskManager
from .page import Page

logger = logging.getLogger("minidb.storage")


class _Frame:
    __slots__ = ("page", "pin_count", "is_dirty")

    def __init__(self):
        self.page: Page | None = None
        self.pin_count = 0
        self.is_dirty = False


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
    ):
        if num_frames < 1:
            raise ValueError("buffer pool needs at least one frame")
        self.disk = disk_manager
        self.log_manager = log_manager  # wired in Phase 6; None until then
        self._frames = [_Frame() for _ in range(num_frames)]
        self._page_table: dict[int, int] = {}
        self._free_frames = list(range(num_frames))
        self._lru: OrderedDict[int, None] = OrderedDict()  # evictable frames, oldest first
        self._lock = threading.RLock()

    @property
    def num_frames(self) -> int:
        return len(self._frames)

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
        self.disk.write_page(frame.page.page_id, frame.page.to_bytes())
        frame.is_dirty = False
        logger.debug("flushed page %d from frame %d", frame.page.page_id, frame_id)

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
        if frame.page is not None:
            logger.debug("evicting page %d from frame %d", frame.page.page_id, frame_id)
            del self._page_table[frame.page.page_id]
        frame.page = None
        return frame_id

    def fetch_page(self, page_id: int) -> Page:
        with self._lock:
            frame_id = self._page_table.get(page_id)
            if frame_id is not None:
                frame = self._frames[frame_id]
                frame.pin_count += 1
                self._lru.pop(frame_id, None)
                return frame.page

            frame_id = self._victim_frame()
            data = self.disk.read_page(page_id)
            frame = self._frames[frame_id]
            frame.page = Page(data=data)
            frame.pin_count = 1
            frame.is_dirty = False
            self._page_table[page_id] = frame_id
            logger.debug("loaded page %d into frame %d", page_id, frame_id)
            return frame.page

    def new_page(self) -> Page:
        with self._lock:
            frame_id = self._victim_frame()
            page_id = self.disk.allocate_page()
            frame = self._frames[frame_id]
            frame.page = Page(page_id=page_id)
            frame.pin_count = 1
            frame.is_dirty = True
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

    def is_cached(self, page_id: int) -> bool:
        with self._lock:
            return page_id in self._page_table

    def close(self) -> None:
        self.flush_all()
        self.disk.fsync()
