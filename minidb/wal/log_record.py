"""Phase 6 — log record types and their binary format.

Physical logging: an UPDATE carries the literal before/after bytes of the byte
range that changed on a page, so redo and undo are both a memcpy and neither
needs to understand what a heap record or a B+Tree node is.

    uint32 length        total bytes, so a forward scan can step record to record
    uint32 crc           CRC32 of every byte after this field
    uint8  type
    uint32 txn_id
    uint64 prev_lsn      previous record of this transaction; 0 ends the chain
    ...    payload       type-specific, see pack()/unpack()

The CRC is what lets recovery tell a torn tail from a real record. Without it a
half-written UPDATE whose length field survived would unpack into plausible
nonsense — a zero image at some page and offset — and redo would apply it.
"""
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum

HEADER_FORMAT = "<IIBIQ"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 21
_CRC_END = 8                                  # the CRC covers raw[8:]


class LogRecordType(IntEnum):
    BEGIN = 1
    COMMIT = 2
    ABORT = 3
    UPDATE = 4
    CLR = 5          # Compensation Log Record, written while undoing
    CHECKPOINT = 6
    END = 7          # transaction fully rolled back or committed; recovery may forget it


@dataclass
class LogRecord:
    type: LogRecordType
    txn_id: int = 0
    prev_lsn: int = 0
    lsn: int = 0                       # assigned by LogManager.append

    # UPDATE / CLR
    page_id: int = 0
    offset: int = 0
    before: bytes = b""
    after: bytes = b""
    undo_next_lsn: int = 0             # CLR: the next LSN of the loser txn still to undo

    # CHECKPOINT
    active_txns: dict[int, int] = field(default_factory=dict)   # txn_id -> last_lsn
    dirty_pages: dict[int, int] = field(default_factory=dict)   # page_id -> rec_lsn

    def _payload(self) -> bytes:
        t = self.type
        if t == LogRecordType.UPDATE:
            if len(self.before) != len(self.after):
                raise ValueError("UPDATE images must be the same length")
            return struct.pack("<IHH", self.page_id, self.offset, len(self.before)) \
                + self.before + self.after
        if t == LogRecordType.CLR:
            return struct.pack("<IHH", self.page_id, self.offset, len(self.before)) \
                + self.before + struct.pack("<Q", self.undo_next_lsn)
        if t == LogRecordType.CHECKPOINT:
            out = [struct.pack("<I", len(self.active_txns))]
            out += [struct.pack("<IQ", k, v) for k, v in sorted(self.active_txns.items())]
            out.append(struct.pack("<I", len(self.dirty_pages)))
            out += [struct.pack("<IQ", k, v) for k, v in sorted(self.dirty_pages.items())]
            return b"".join(out)
        return b""

    def pack(self) -> bytes:
        body = struct.pack("<BIQ", int(self.type), self.txn_id, self.prev_lsn) + self._payload()
        return struct.pack("<II", _CRC_END + len(body), zlib.crc32(body)) + body

    @staticmethod
    def is_intact(raw: bytes) -> bool:
        """True when raw is exactly one record whose checksum still matches."""
        if len(raw) < HEADER_SIZE:
            return False
        length, crc = struct.unpack_from("<II", raw, 0)
        return length == len(raw) and zlib.crc32(raw[_CRC_END:]) == crc

    @classmethod
    def unpack(cls, buf: bytes, lsn: int = 0) -> "LogRecord":
        _length, _crc, type_id, txn_id, prev_lsn = struct.unpack_from(HEADER_FORMAT, buf, 0)
        rec = cls(type=LogRecordType(type_id), txn_id=txn_id, prev_lsn=prev_lsn, lsn=lsn)
        pos = HEADER_SIZE
        if rec.type == LogRecordType.UPDATE:
            rec.page_id, rec.offset, n = struct.unpack_from("<IHH", buf, pos)
            pos += 8
            rec.before = buf[pos:pos + n]
            rec.after = buf[pos + n:pos + 2 * n]
        elif rec.type == LogRecordType.CLR:
            rec.page_id, rec.offset, n = struct.unpack_from("<IHH", buf, pos)
            pos += 8
            rec.before = buf[pos:pos + n]
            rec.undo_next_lsn = struct.unpack_from("<Q", buf, pos + n)[0]
        elif rec.type == LogRecordType.CHECKPOINT:
            (n_txn,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            for _ in range(n_txn):
                txn, last = struct.unpack_from("<IQ", buf, pos)
                rec.active_txns[txn] = last
                pos += 12
            (n_pages,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            for _ in range(n_pages):
                page, rec_lsn = struct.unpack_from("<IQ", buf, pos)
                rec.dirty_pages[page] = rec_lsn
                pos += 12
        return rec
