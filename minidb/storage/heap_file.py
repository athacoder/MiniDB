"""Phase 3 — variable-length records in slotted pages.

Page layout after the canonical 21-byte header (§9.1):

    [21] next_page_id (uint32)          chain to the next heap page
    [25] slot directory, growing  ->    (offset uint16, length int16) per slot
         ... free space ...
         <-  record bytes, growing back from the end of the page

The two grow toward each other; free space is what is left between them.
A slot with length == -1 is a tombstone: the record is gone, but the slot
number is never reused, so every RID handed out stays valid forever.
"""
import logging
import struct
from typing import Iterator

from ..config import MAX_RECORD_SIZE, PAGE_SIZE
from ..errors import PageFullError, PageNotFoundError
from ..types import INVALID_PAGE_ID, RID
from .buffer_pool import BufferPoolManager
from .page import HEADER_SIZE, Page, PageType

logger = logging.getLogger("minidb.storage")

OFF_NEXT_PAGE = HEADER_SIZE          # 21
SLOT_DIR_START = OFF_NEXT_PAGE + 4   # 25
SLOT_FORMAT = "<Hh"                  # (offset, length); length -1 == tombstone
SLOT_SIZE = struct.calcsize(SLOT_FORMAT)
TOMBSTONE = -1


def _next_page_id(page: Page) -> int:
    return struct.unpack_from("<I", page.data, OFF_NEXT_PAGE)[0]


def _set_next_page_id(page: Page, value: int) -> None:
    struct.pack_into("<I", page.data, OFF_NEXT_PAGE, value)


def _read_slot(page: Page, slot: int) -> tuple[int, int]:
    return struct.unpack_from(SLOT_FORMAT, page.data, SLOT_DIR_START + slot * SLOT_SIZE)


def _write_slot(page: Page, slot: int, offset: int, length: int) -> None:
    struct.pack_into(SLOT_FORMAT, page.data, SLOT_DIR_START + slot * SLOT_SIZE, offset, length)


def init_heap_page(page: Page) -> None:
    page.page_type = PageType.HEAP
    page.slot_count = 0
    page.free_space_ptr = PAGE_SIZE
    _set_next_page_id(page, INVALID_PAGE_ID)


def free_space(page: Page) -> int:
    dir_end = SLOT_DIR_START + page.slot_count * SLOT_SIZE
    return page.free_space_ptr - dir_end


def _insert_into_page(page: Page, data: bytes) -> int | None:
    """Append a record, or return None if it does not fit alongside a new slot."""
    need = len(data) + SLOT_SIZE
    if free_space(page) < need:
        return None
    slot = page.slot_count
    offset = page.free_space_ptr - len(data)
    page.data[offset:offset + len(data)] = data
    _write_slot(page, slot, offset, len(data))
    page.free_space_ptr = offset
    page.slot_count = slot + 1
    return slot


class HeapFile:
    """An unordered collection of records spread across a chain of heap pages."""

    def __init__(self, bpm: BufferPoolManager, first_page_id: int | None = None):
        self.bpm = bpm
        if first_page_id is None:
            page = bpm.new_page()
            init_heap_page(page)
            self.first_page_id = page.page_id
            bpm.unpin_page(page.page_id, is_dirty=True)
        else:
            self.first_page_id = first_page_id
        self._last_page_id = self._walk_to_last()

    def _walk_to_last(self) -> int:
        page_id = self.first_page_id
        while True:
            page = self.bpm.fetch_page(page_id)
            try:
                nxt = _next_page_id(page)
            finally:
                self.bpm.unpin_page(page_id, is_dirty=False)
            if nxt == INVALID_PAGE_ID:
                return page_id
            page_id = nxt

    def _append_page(self) -> int:
        new_page = self.bpm.new_page()
        init_heap_page(new_page)
        new_id = new_page.page_id
        self.bpm.unpin_page(new_id, is_dirty=True)

        tail = self.bpm.fetch_page(self._last_page_id)
        _set_next_page_id(tail, new_id)
        self.bpm.unpin_page(self._last_page_id, is_dirty=True)
        self._last_page_id = new_id
        logger.debug("heap file grew: new page %d", new_id)
        return new_id

    def insert_record(self, data: bytes) -> RID:
        if len(data) > MAX_RECORD_SIZE:
            raise PageFullError(
                f"record of {len(data)} bytes exceeds MAX_RECORD_SIZE ({MAX_RECORD_SIZE})"
            )
        # ponytail: append-only page selection — space freed by deletes in earlier
        # pages is not reused. Add a free-space map if a delete-heavy workload needs it.
        #
        # _last_page_id is only a hint. A rolled-back append leaves it naming a page
        # that was reset to blank and unlinked; inserting there would put rows where
        # scan() can never reach them. So the tail is re-checked on every insert.
        for _attempt in range(3):   # stale hint -> rewalk, full tail -> grow, then insert
            page_id = self._last_page_id
            page = self.bpm.fetch_page(page_id)
            is_tail = page.page_type == PageType.HEAP and _next_page_id(page) == INVALID_PAGE_ID
            slot = _insert_into_page(page, data) if is_tail else None
            self.bpm.unpin_page(page_id, is_dirty=slot is not None)
            if slot is not None:
                return (page_id, slot)
            if is_tail:
                self._append_page()
            else:
                self._last_page_id = self._walk_to_last()
        raise PageFullError("record did not fit even in a fresh page")

    def get_record(self, rid: RID) -> bytes:
        page_id, slot = rid
        page = self.bpm.fetch_page(page_id)
        try:
            if slot < 0 or slot >= page.slot_count:
                raise PageNotFoundError(f"no slot {slot} on page {page_id}")
            offset, length = _read_slot(page, slot)
            if length == TOMBSTONE:
                raise PageNotFoundError(f"record {rid} was deleted")
            return bytes(page.data[offset:offset + length])
        finally:
            self.bpm.unpin_page(page_id, is_dirty=False)

    def delete_record(self, rid: RID) -> None:
        page_id, slot = rid
        page = self.bpm.fetch_page(page_id)
        dirty = False
        try:
            if slot < 0 or slot >= page.slot_count:
                raise PageNotFoundError(f"no slot {slot} on page {page_id}")
            offset, length = _read_slot(page, slot)
            if length == TOMBSTONE:
                raise PageNotFoundError(f"record {rid} is already deleted")
            _write_slot(page, slot, offset, TOMBSTONE)
            dirty = True
        finally:
            self.bpm.unpin_page(page_id, is_dirty=dirty)

    def scan(self) -> Iterator[tuple[RID, bytes]]:
        page_id = self.first_page_id
        while page_id != INVALID_PAGE_ID:
            page = self.bpm.fetch_page(page_id)
            try:
                rows = []
                for slot in range(page.slot_count):
                    offset, length = _read_slot(page, slot)
                    if length != TOMBSTONE:
                        rows.append(((page_id, slot), bytes(page.data[offset:offset + length])))
                nxt = _next_page_id(page)
            finally:
                self.bpm.unpin_page(page_id, is_dirty=False)
            yield from rows  # yield with the page unpinned so callers may hold the iterator
            page_id = nxt
