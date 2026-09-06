"""The top-level engines, wiring every layer together.

``Engine`` owns the storage stack — disk manager, buffer pool, WAL, lock table,
recovery, transactions — and a fixed header at page 0 holding a handful of
uint32 slots. That header is the bootstrapping trick from spec §9/Phase 9: the
engine has to be able to find its own metadata before it knows anything else,
so its location is hardcoded rather than looked up.

Two things are built on it:

  * ``MiniDBKV``  — the Tier 1 embedded key-value store
  * ``Database``  — the Tier 2 relational database (see catalog/ and sql/)

Every page change is logged before the page may reach disk, and every commit
forces the log, so opening a file after a hard kill replays committed work and
rolls back everything else.
"""
import logging
import struct
from contextlib import contextmanager
from dataclasses import dataclass

from .catalog.catalog import Catalog
from .config import DEFAULT_BUFFER_POOL_FRAMES, LOCK_WAIT_TIMEOUT_MS, MAX_RECORD_SIZE
from .errors import StorageError
from .sql.ast import SelectStmt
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
OFF_MAGIC = HEADER_SIZE        # 21
OFF_KIND = OFF_MAGIC + 4       # 25
OFF_SLOTS = OFF_KIND + 1       # 26

KIND_KV = 1
KIND_SQL = 2

MAX_VALUE_SIZE = MAX_RECORD_SIZE


class Engine:
    """Storage stack plus a slotted header page. Subclasses say what the slots mean."""

    KIND = 0
    KIND_NAME = "minidb"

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
                with self._write_txn():
                    header = self.bpm.new_page()
                    if header.page_id != HEADER_PAGE_ID:
                        raise StorageError(
                            f"header must be page {HEADER_PAGE_ID}, got {header.page_id}"
                        )
                    header.page_type = PageType.CATALOG
                    header.data[OFF_MAGIC:OFF_MAGIC + 4] = MAGIC
                    header.data[OFF_KIND] = self.KIND
                    self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=True)
                    self._bootstrap()
            else:
                self._check_header()
                self._load()
        except Exception:
            self.disk.close()  # don't strand the file handle on a failed open
            self._closed = True
            raise

    # ------------------------------------------------------------- header

    def _check_header(self) -> None:
        header = self.bpm.fetch_page(HEADER_PAGE_ID)
        try:
            if bytes(header.data[OFF_MAGIC:OFF_MAGIC + 4]) != MAGIC:
                raise StorageError(f"{self.path} is not a MiniDB file")
            if header.data[OFF_KIND] != self.KIND:
                raise StorageError(
                    f"{self.path} is not a {self.KIND_NAME} file "
                    f"(header says kind {header.data[OFF_KIND]})"
                )
        finally:
            self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=False)

    def _slot(self, index: int) -> int:
        header = self.bpm.fetch_page(HEADER_PAGE_ID)
        try:
            return struct.unpack_from("<I", header.data, OFF_SLOTS + 4 * index)[0]
        finally:
            self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=False)

    def _set_slot(self, index: int, value: int) -> None:
        header = self.bpm.fetch_page(HEADER_PAGE_ID)
        struct.pack_into("<I", header.data, OFF_SLOTS + 4 * index, value)
        self.bpm.unpin_page(HEADER_PAGE_ID, is_dirty=True)

    def _bootstrap(self) -> None:
        """Create the on-disk structures for a brand new file."""
        raise NotImplementedError

    def _load(self) -> None:
        """Attach to the structures an existing file already has."""
        raise NotImplementedError

    # -------------------------------------------------------- transactions

    def begin(self) -> Transaction:
        return self.txns.begin()

    def commit(self, txn: Transaction) -> None:
        self.txns.commit(txn)

    def abort(self, txn: Transaction) -> None:
        self.txns.abort(txn)

    @contextmanager
    def transaction(self):
        """with db.transaction() as txn: ... — commits on exit, aborts on exception."""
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

    # ----------------------------------------------------------- lifecycle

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

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class MiniDBKV(Engine):
    """A persistent, crash-safe, ordered key-value store.

        key --[B+Tree]--> RID --[HeapFile]--> value bytes

    Keys are byte strings ordered lexicographically (see ``minidb.encode_int_key``
    for storing integers in that order). Values are opaque bytes up to
    MAX_VALUE_SIZE.

    Writes run in a transaction: pass one explicitly to group several writes, or
    let each call auto-commit on its own.
    """

    KIND = KIND_KV
    KIND_NAME = "key-value store"

    SLOT_HEAP = 0
    SLOT_INDEX = 1

    def _bootstrap(self) -> None:
        self.heap = HeapFile(self.bpm)
        self.index = BPlusTree(self.bpm)
        self._set_slot(self.SLOT_HEAP, self.heap.first_page_id)
        self._set_slot(self.SLOT_INDEX, self.index.meta_page_id)
        logger.debug(
            "bootstrapped kv: heap=%d index=%d",
            self.heap.first_page_id, self.index.meta_page_id,
        )

    def _load(self) -> None:
        self.heap = HeapFile(self.bpm, first_page_id=self._slot(self.SLOT_HEAP))
        self.index = BPlusTree(self.bpm, meta_page_id=self._slot(self.SLOT_INDEX))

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


@dataclass
class Result:
    """What one statement produced: named columns and the rows under them."""

    columns: list[str]
    rows: list[list]

    @property
    def rowcount(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


class Database(Engine):
    """The relational engine: SQL in, rows out.

        db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        db.execute("INSERT INTO users VALUES (1, 'ada')")
        db.execute("SELECT name FROM users WHERE id = 1").rows   # [['ada']]

    Each statement runs in its own transaction unless one is passed in, so a
    multi-statement change can be made atomic by opening a transaction first.
    """

    KIND = KIND_SQL
    KIND_NAME = "SQL database"

    SLOT_CATALOG = 0

    def _bootstrap(self) -> None:
        self.catalog = Catalog(self.bpm)
        self._set_slot(self.SLOT_CATALOG, self.catalog.heap_page_id)
        logger.debug("bootstrapped sql database: catalog=%d", self.catalog.heap_page_id)

    def _load(self) -> None:
        self.catalog = Catalog(self.bpm, heap_page_id=self._slot(self.SLOT_CATALOG))

    def execute(self, sql: str, txn: Transaction | None = None) -> Result:
        """Parse, plan and run one statement."""
        from .sql.parser import parse
        from .sql.planner import plan

        statement = parse(sql)
        read_only = isinstance(statement, SelectStmt)
        try:
            if read_only:
                with self._scope(txn, LockMode.SHARED):
                    return self._run(plan(statement, self.catalog))
            with self._write_txn(txn):
                return self._run(plan(statement, self.catalog))
        except Exception:
            if not read_only:
                # A rolled-back CREATE or DROP must not linger in the in-memory view.
                self.catalog.reload()
            raise

    def _run(self, operator) -> Result:
        # ponytail: rows are materialised rather than streamed, so a result set
        # never outlives the transaction that produced it. Stream with an explicit
        # cursor object if result sets ever get big enough to matter.
        rows = [row.values for row in operator]
        return Result(operator.desc.labels(), rows)

    def explain(self, sql: str) -> str:
        """The physical plan for a statement, without running it."""
        from .sql.parser import parse
        from .sql.planner import explain as render, plan

        return render(plan(parse(sql), self.catalog))

    @property
    def tables(self) -> list[str]:
        return self.catalog.table_names()
