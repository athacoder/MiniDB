"""Canonical page layout (spec §9.1). Every page type shares this 21-byte header."""
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum

from ..config import PAGE_SIZE

HEADER_FORMAT = "<IQBHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 21
assert HEADER_SIZE == 21

OFF_PAGE_ID = 0
OFF_PAGE_LSN = 4
OFF_PAGE_TYPE = 12
OFF_SLOT_COUNT = 13
OFF_FREE_SPACE_PTR = 15
OFF_CHECKSUM = 17

PAYLOAD_SIZE = PAGE_SIZE - HEADER_SIZE  # 4075


class PageType(IntEnum):
    FREE = 0
    HEAP = 1
    BTREE_INTERNAL = 2
    BTREE_LEAF = 3
    CATALOG = 4


@dataclass
class PageHeader:
    page_id: int
    page_lsn: int = 0
    page_type: int = PageType.FREE
    slot_count: int = 0
    free_space_ptr: int = PAGE_SIZE
    checksum: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            HEADER_FORMAT,
            self.page_id,
            self.page_lsn,
            self.page_type,
            self.slot_count,
            self.free_space_ptr,
            self.checksum,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> "PageHeader":
        return cls(*struct.unpack_from(HEADER_FORMAT, buf, 0))


def compute_checksum(data) -> int:
    """CRC32 over everything after the checksum field (offset 21 onward)."""
    return zlib.crc32(bytes(data[HEADER_SIZE:PAGE_SIZE])) & 0xFFFFFFFF


def blank_page_bytes(page_id: int) -> bytes:
    """The exact bytes a freshly allocated page holds on disk.

    DiskManager.allocate_page and BufferPoolManager.new_page must agree on this
    down to the byte: the WAL logs a new page as a diff against it, so any
    disagreement would leave redo restoring only part of the page.
    """
    buf = bytearray(PAGE_SIZE)
    struct.pack_into("<I", buf, OFF_PAGE_ID, page_id)
    struct.pack_into("<I", buf, OFF_CHECKSUM, compute_checksum(buf))
    return bytes(buf)


class Page:
    """A mutable 4096-byte page. Header fields read/write directly into the buffer."""

    __slots__ = ("data",)

    def __init__(self, page_id: int = 0, data: bytes | None = None):
        if data is None:
            self.data = bytearray(PAGE_SIZE)
            self.page_id = page_id
            self.free_space_ptr = PAGE_SIZE
        else:
            if len(data) != PAGE_SIZE:
                raise ValueError(f"page must be {PAGE_SIZE} bytes, got {len(data)}")
            self.data = bytearray(data)

    def _get(self, fmt: str, off: int) -> int:
        return struct.unpack_from(fmt, self.data, off)[0]

    def _set(self, fmt: str, off: int, value: int) -> None:
        struct.pack_into(fmt, self.data, off, value)

    @property
    def page_id(self) -> int:
        return self._get("<I", OFF_PAGE_ID)

    @page_id.setter
    def page_id(self, v: int) -> None:
        self._set("<I", OFF_PAGE_ID, v)

    @property
    def page_lsn(self) -> int:
        return self._get("<Q", OFF_PAGE_LSN)

    @page_lsn.setter
    def page_lsn(self, v: int) -> None:
        self._set("<Q", OFF_PAGE_LSN, v)

    @property
    def page_type(self) -> int:
        return self._get("<B", OFF_PAGE_TYPE)

    @page_type.setter
    def page_type(self, v: int) -> None:
        self._set("<B", OFF_PAGE_TYPE, int(v))

    @property
    def slot_count(self) -> int:
        return self._get("<H", OFF_SLOT_COUNT)

    @slot_count.setter
    def slot_count(self, v: int) -> None:
        self._set("<H", OFF_SLOT_COUNT, v)

    @property
    def free_space_ptr(self) -> int:
        return self._get("<H", OFF_FREE_SPACE_PTR)

    @free_space_ptr.setter
    def free_space_ptr(self, v: int) -> None:
        self._set("<H", OFF_FREE_SPACE_PTR, v)

    @property
    def checksum(self) -> int:
        return self._get("<I", OFF_CHECKSUM)

    @checksum.setter
    def checksum(self, v: int) -> None:
        self._set("<I", OFF_CHECKSUM, v)

    def update_checksum(self) -> None:
        self.checksum = compute_checksum(self.data)

    def verify_checksum(self) -> bool:
        return self.checksum == compute_checksum(self.data)

    def header(self) -> PageHeader:
        return PageHeader.unpack(self.data)

    def to_bytes(self) -> bytes:
        return bytes(self.data)
