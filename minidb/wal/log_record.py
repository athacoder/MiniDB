"""Phase 6 — log record types and their binary format.

Physical logging: an UPDATE carries the literal before/after bytes of the byte
range that changed on a page, so redo and undo are both a memcpy and neither
needs to understand what a heap record or a B+Tree node is.

    uint32 length        total bytes, so a forward scan can step record to record
    uint8  type
    uint32 txn_id
    uint64 prev_lsn      previous record of this transaction; 0 ends the chain
    ...    payload       type-specific, see pack()/unpack()
"""
import struct
from dataclasses import dataclass, field
from enum import IntEnum

HEADER_FORMAT = "<IBIQ"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 17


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
        payload = self._payload()
        length = HEADER_SIZE + len(payload)
        return struct.pack(HEADER_FORMAT, length, int(self.type), self.txn_id, self.prev_lsn) \
            + payload

    @classmethod
    def unpack(cls, buf: bytes, lsn: int = 0) -> "LogRecord":
        length, type_id, txn_id, prev_lsn = struct.unpack_from(HEADER_FORMAT, buf, 0)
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
