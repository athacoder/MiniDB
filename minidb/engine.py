"""Phase 5-7 — the embedded store, now write-ahead logged and crash-recoverable.

Layout on disk: page 0 is a fixed header page (the bootstrapping trick from
spec §9/Phase 9 — the engine has to find its own metadata before it knows
anything else) holding the root page ids of the heap file and the index.

    key --[B+Tree]--> RID --[HeapFile]--> value bytes

Every page change is logged before the page may reach disk, and every commit
forces the log, so an open() after a hard kill replays committed work and rolls
back everything else.
"""
import logging
import struct
from contextlib import contextmanager

from .config import DEFAULT_BUFFER_POOL_FRAMES, LOCK_WAIT_TIMEOUT_MS, MAX_RECORD_SIZE
from .errors import StorageError
from .index.bplus_tree import BPlusTree
from .recovery.recovery_manager import RecoveryManager
from .storage.buffer_pool import BufferPoolManager
from .storage.disk_manager import DiskManager
from .storage.heap_file import HeapFile
from .storage.page import HEADER_SIZE, PageType
from .txn.lock_manager import LockManager, LockMode
from .txn.transaction import Transaction, TransactionManager
from .wal.log_manager import FIRST_LSN, LogManager

logger = logging.getLogger("minidb.engine")

HEADER_PAGE_ID = 0
MAGIC = b"MDB1"
OFF_MAGIC = HEADER_SIZE             # 21
OFF_HEAP_ROOT = OFF_MAGIC + 4       # 25
OFF_INDEX_META = OFF_HEAP_ROOT + 4  # 29

MAX_VALUE_SIZE = MAX_RECORD_SIZE


class MiniDBKV:
    """A persistent, crash-safe, ordered key-value store.

    Keys are byte strings ordered lexicographically (see
    ``minidb.encode_int_key`` for storing integers in that order). Values are
    opaque bytes up to MAX_VALUE_SIZE.

    Writes run in a transaction: pass one explicitly to group several writes,
    or let each call auto-commit on its own.
    """

    def __init__(
        self,
        path: str,
        frames: int = DEFAULT_BUFFER_POOL_FRAMES,
        wal_path: str | None = None,
        sync_on_commit: bool = True,
        lock_timeout_ms: int = LOCK_WAIT_TIMEOUT_MS,
    ):
        self.path = path
        self.wal_path = wal_path or path + ".wal"
        self._closed = False
        self.disk = DiskManager(path)
        try:
            self.log = LogManager(self.wal_path)
            self.locks = LockManager(timeout_ms=lock_timeout_ms)
            self.bpm = BufferPoolManager(
                self.disk, num_frames=frames, log_manager=self.log, lock_manager=self.locks
            )
            self.recovery = RecoveryManager(self.bpm, self.log)
            self.txns = TransactionManager(
                self.bpm, self.log, self.recovery,
                lock_manager=self.locks, sync_on_commit=sync_on_commit,
            )
            if self.log.end_lsn > FIRST_LSN:
                self.recovery.recover()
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

    # ----------------------------------------------------------- bootstrap

    def _bootstrap(self) -> tuple[int, int]:
        with self._write_txn() as txn:
            header = self.bpm.new_page()
            if header.page_id != HEADER_PAGE_ID:
                raise StorageError(f"header must be page {HEADER_PAGE_ID}, got {header.page_id}")
            header.page_type = PageType.CATALOG
            heap = HeapFile(self.bpm)
            index = BPlusTree(self.bpm)
            header.data[OFF_MAGIC:OFF_MAGIC + 4] = MAGIC
            struct.pack_into(
                "<II", header.data, OFF_HEAP_ROOT, heap.first_page_id, index.meta_page_id
            )
            self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=True)
        logger.debug("bootstrapped: heap=%d index=%d", heap.first_page_id, index.meta_page_id)
        return heap.first_page_id, index.meta_page_id

    def _read_header(self) -> tuple[int, int]:
        header = self.bpm.fetch_page(HEADER_PAGE_ID)
        try:
            if bytes(header.data[OFF_MAGIC:OFF_MAGIC + 4]) != MAGIC:
                raise StorageError(f"{self.path} is not a MiniDB file")
            return struct.unpack_from("<II", header.data, OFF_HEAP_ROOT)
        finally:
            self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=False)

    # --------------------------------------------------------- transactions

    def begin(self) -> Transaction:
        return self.txns.begin()

    def commit(self, txn: Transaction) -> None:
        self.txns.commit(txn)

    def abort(self, txn: Transaction) -> None:
        self.txns.abort(txn)

    @contextmanager
    def transaction(self):
        """with kv.transaction() as txn: ... — commits on exit, aborts on exception."""
        txn = self.txns.begin()
        prior, self.bpm.current_txn = self.bpm.current_txn, txn
        try:
            yield txn
        except Exception:
            self.bpm.current_txn = txn
            self.txns.abort(txn)
            raise
        else:
            self.bpm.current_txn = txn
            self.txns.commit(txn)
        finally:
            self.bpm.current_txn = prior

    @contextmanager
    def _scope(self, txn: Transaction | None, mode: LockMode):
        """Run the body as `txn`, locking every page it touches in `mode`."""
        prior_txn, prior_mode = self.bpm.current_txn, self.bpm.lock_mode
        self.bpm.current_txn, self.bpm.lock_mode = txn, mode
        try:
            yield txn
        finally:
            self.bpm.current_txn, self.bpm.lock_mode = prior_txn, prior_mode

    @contextmanager
    def _write_txn(self, txn: Transaction | None = None):
        """Run a write under `txn`, or under a fresh auto-committing one."""
        if txn is not None:
            txn.ensure_active()
            with self._scope(txn, LockMode.EXCLUSIVE):
                yield txn
            return
        with self.transaction() as auto:
            yield auto

    # ---------------------------------------------------------------- reads

    def get(self, key: bytes, txn: Transaction | None = None) -> bytes | None:
        """Reads outside a transaction take no locks and so may see uncommitted
        rows; pass a txn to read at the isolation Strict 2PL provides."""
        with self._scope(txn, LockMode.SHARED):
            rid = self.index.search(bytes(key))
            return None if rid is None else self.heap.get_record(rid)

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        txn: Transaction | None = None,
    ):
        """Ordered iteration over [start_key, end_key], both bounds inclusive."""
        cursor = self.index.range_scan(start_key, end_key)
        while True:
            # Lock only while stepping the index and reading the row, never while
            # the caller is off doing something else with the value.
            with self._scope(txn, LockMode.SHARED):
                try:
                    key, rid = next(cursor)
                except StopIteration:
                    return
                value = self.heap.get_record(rid)
            yield key, value

    def __contains__(self, key: bytes) -> bool:
        return self.index.search(bytes(key)) is not None

    def __len__(self) -> int:
        return sum(1 for _ in self.index.range_scan())

    # --------------------------------------------------------------- writes

    def put(self, key: bytes, value: bytes, txn: Transaction | None = None) -> None:
        """Insert or overwrite. Values are relocated, never patched in place,
        because a new value rarely has the old one's length."""
        if len(value) > MAX_VALUE_SIZE:
            raise StorageError(
                f"value of {len(value)} bytes exceeds MAX_VALUE_SIZE ({MAX_VALUE_SIZE})"
            )
        key = bytes(key)
        with self._write_txn(txn):
            old_rid = self.index.search(key)
            new_rid = self.heap.insert_record(bytes(value))
            if old_rid is None:
                self.index.insert(key, new_rid)
            else:
                self.index.update(key, new_rid)
                self.heap.delete_record(old_rid)

    def delete(self, key: bytes, txn: Transaction | None = None) -> bool:
        """Returns False if the key was not present."""
        key = bytes(key)
        with self._write_txn(txn):
            rid = self.index.search(key)
            if rid is None:
                return False
            self.index.delete(key)
            self.heap.delete_record(rid)
            return True

    # ------------------------------------------------------------ lifecycle

    def flush(self) -> None:
        """Make everything written so far durable."""
        self.bpm.flush_all()
        self.disk.fsync()
        self.log.flush()

    def close(self) -> None:
        if not self._closed:
            self.flush()
            self.log.close()
            self.disk.close()
            self._closed = True

    def __enter__(self) -> "MiniDBKV":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
