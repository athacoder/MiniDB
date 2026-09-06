"""Phase 6 — append-only log with LSN assignment and force-at-commit durability.

An LSN is the byte offset of its record in the log file, which makes "is this
record durable?" a comparison rather than a lookup. The file opens with an
8-byte magic so the first real record lands at offset 8 and LSN 0 stays
reserved for "no LSN yet" (§9.2).
"""
import logging
import os
import threading
from typing import Iterator

from ..errors import RecoveryError
from .log_record import HEADER_SIZE, LogRecord, LogRecordType

logger = logging.getLogger("minidb.wal")

MAGIC = b"MDBWAL01"
FIRST_LSN = len(MAGIC)


class LogManager:
    def __init__(self, path: str):
        self.path = path
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags, 0o644)
        self._lock = threading.Lock()
        size = os.fstat(self._fd).st_size
        if size == 0:
            os.write(self._fd, MAGIC)
            os.fsync(self._fd)
            size = len(MAGIC)
        else:
            os.lseek(self._fd, 0, os.SEEK_SET)
            if os.read(self._fd, len(MAGIC)) != MAGIC:
                raise RecoveryError(f"{path} is not a MiniDB log")
        self._end_lsn = size          # offset the next record will be written at
        self._flushed_upto = size     # everything below this offset is durable
        self._buffer: list[bytes] = []
        self._closed = False

    @property
    def end_lsn(self) -> int:
        return self._end_lsn

    @property
    def flushed_upto(self) -> int:
        return self._flushed_upto

    def append(self, record: LogRecord) -> int:
        """Buffer a record and hand back its LSN. Durable only after flush()."""
        with self._lock:
            record.lsn = self._end_lsn
            data = record.pack()
            self._buffer.append(data)
            self._end_lsn += len(data)
            logger.debug(
                "append %s txn=%d lsn=%d", record.type.name, record.txn_id, record.lsn
            )
            return record.lsn

    def flush(self, upto_lsn: int | None = None) -> None:
        """Make every record up to and including upto_lsn durable.

        Buffered records are only ever written as whole records, so _flushed_upto
        always sits on a record boundary: _flushed_upto > lsn therefore means the
        record starting at lsn is entirely on disk.
        """
        with self._lock:
            if upto_lsn is not None and upto_lsn < self._flushed_upto:
                return
            if not self._buffer:
                if upto_lsn is None:
                    os.fsync(self._fd)
                return
            data = b"".join(self._buffer)
            self._buffer.clear()
            os.lseek(self._fd, self._flushed_upto, os.SEEK_SET)
            written = 0
            while written < len(data):
                written += os.write(self._fd, data[written:])
            os.fsync(self._fd)
            self._flushed_upto += len(data)
            logger.debug("flushed log through %d", self._flushed_upto)

    def read_records(self) -> Iterator[LogRecord]:
        """Replay the log from the start. Stops cleanly at a torn trailing record,
        which is exactly what a crash mid-append leaves behind."""
        self.flush()
        with self._lock:
            os.lseek(self._fd, 0, os.SEEK_SET)
            blob = b""
            while chunk := os.read(self._fd, 1 << 20):
                blob += chunk
        pos = FIRST_LSN
        while pos + HEADER_SIZE <= len(blob):
            length = int.from_bytes(blob[pos:pos + 4], "little")
            if length < HEADER_SIZE or pos + length > len(blob):
                logger.debug("stopping at torn record at offset %d", pos)
                break
            yield LogRecord.unpack(blob[pos:pos + length], lsn=pos)
            pos += length

    def close(self) -> None:
        if not self._closed:
            self.flush()
            os.close(self._fd)
            self._closed = True

    def __enter__(self) -> "LogManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
