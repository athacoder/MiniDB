"""Phase 6 — append-only log with LSN assignment and force-at-commit durability.

    [0]  magic   b"MDBWAL02"
    [8]  base    uint64, the LSN of file offset 0
    [16] records, back to back

A record's LSN is base plus its offset in the file. A fresh log has base 0, so an
LSN is simply a byte offset, and "is this record durable?" is a comparison rather
than a lookup. LSN 0 stays reserved for "no LSN yet" (§9.2) because the first
record cannot start before offset 16.

base only moves when a cleanly closed engine truncates the log. LSNs then carry
on from where they stopped instead of restarting: data pages keep the old values
in their page_lsn, and redo's idempotency check compares against those.

On open the log is scanned for its last intact record and cut there. A crash
mid-append leaves a torn or garbage tail, and leaving it in place would put every
later record behind something the recovery scan cannot step over.
"""
import logging
import os
import struct
import threading
from typing import Iterator

from ..errors import RecoveryError
from .log_record import HEADER_SIZE, LogRecord

logger = logging.getLogger("minidb.wal")

MAGIC = b"MDBWAL02"
FILE_HEADER = struct.Struct("<8sQ")
FIRST_LSN = FILE_HEADER.size   # 16 — where the first record of a fresh log lands
_BINARY = getattr(os, "O_BINARY", 0)


def _intact_records(blob: bytes) -> Iterator[tuple[int, bytes]]:
    """(file offset, raw bytes) of each intact record, stopping at the first that is not."""
    pos = FIRST_LSN
    while pos + HEADER_SIZE <= len(blob):
        length = int.from_bytes(blob[pos:pos + 4], "little")
        raw = blob[pos:pos + length]
        if length < HEADER_SIZE or len(raw) < length or not LogRecord.is_intact(raw):
            return
        yield pos, raw
        pos += length


class LogManager:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._closed = False
        self._buffer: list[bytes] = []
        try:
            os.remove(path + ".tmp")   # a truncation that died before its rename
        except FileNotFoundError:
            pass
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT | _BINARY, 0o644)
        try:
            self._base = self._read_or_create_header()
            size = os.fstat(self._fd).st_size
            end = FIRST_LSN
            for offset, raw in _intact_records(self._read_range(0, size)):
                end = offset + len(raw)
            if end < size:
                logger.warning("%s: discarding %d bytes of torn log tail", path, size - end)
                os.ftruncate(self._fd, end)
                os.fsync(self._fd)
        except BaseException:
            os.close(self._fd)
            raise
        self._end_lsn = self._base + end        # LSN the next record will get
        self._flushed_upto = self._end_lsn      # every LSN below this is durable

    def _read_range(self, offset: int, size: int) -> bytes:
        os.lseek(self._fd, offset, os.SEEK_SET)
        out = b""
        while len(out) < size:
            chunk = os.read(self._fd, size - len(out))
            if not chunk:
                break
            out += chunk
        return out

    def _read_or_create_header(self) -> int:
        size = os.fstat(self._fd).st_size
        if size < FILE_HEADER.size:
            # Only a log whose creation was cut short is this small, and it cannot
            # hold a record yet. Anything else this short is not ours.
            head = self._read_range(0, size)
            if not FILE_HEADER.pack(MAGIC, 0).startswith(head):
                raise RecoveryError(f"{self.path} is not a MiniDB log")
            os.lseek(self._fd, 0, os.SEEK_SET)
            os.write(self._fd, FILE_HEADER.pack(MAGIC, 0))
            os.fsync(self._fd)
            return 0
        magic, base = FILE_HEADER.unpack(self._read_range(0, FILE_HEADER.size))
        if magic != MAGIC:
            raise RecoveryError(f"{self.path} is not a MiniDB log")
        return base

    @property
    def end_lsn(self) -> int:
        return self._end_lsn

    @property
    def flushed_upto(self) -> int:
        return self._flushed_upto

    @property
    def has_records(self) -> bool:
        return self._end_lsn > self._base + FIRST_LSN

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
            os.lseek(self._fd, self._flushed_upto - self._base, os.SEEK_SET)
            written = 0
            while written < len(data):
                written += os.write(self._fd, data[written:])
            os.fsync(self._fd)
            # Only now: a write that fails partway must leave the records buffered,
            # so the next flush rewrites them over whatever the failure left behind.
            self._buffer.clear()
            self._flushed_upto += len(data)
            logger.debug("flushed log through %d", self._flushed_upto)

    def read_records(self) -> Iterator[LogRecord]:
        """Replay the log from the start."""
        self.flush()
        with self._lock:
            blob = self._read_range(0, os.fstat(self._fd).st_size)
        for offset, raw in _intact_records(blob):
            yield LogRecord.unpack(raw, lsn=self._base + offset)

    def close(self, truncate: bool = False) -> None:
        """Flush and close. With truncate, also replace the log by an empty one
        whose LSNs continue from here — only safe once every change it describes
        is durable in the data file and no transaction is still open."""
        if self._closed:
            return
        self.flush()
        os.close(self._fd)
        self._closed = True
        if truncate and self.has_records:
            self._truncate()

    def _truncate(self) -> None:
        # Written to a side file and renamed over the log, so a crash at any point
        # leaves either the whole old log or the complete new one: never a header
        # that renumbers records it does not describe.
        tmp = self.path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _BINARY, 0o644)
        try:
            os.write(fd, FILE_HEADER.pack(MAGIC, self._end_lsn - FIRST_LSN))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self.path)
        if hasattr(os, "O_DIRECTORY"):   # make the rename itself durable (POSIX)
            dir_fd = os.open(os.path.dirname(os.path.abspath(self.path)), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        self._base = self._end_lsn - FIRST_LSN
        logger.debug("log truncated; next LSN %d", self._end_lsn)

    def __enter__(self) -> "LogManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
