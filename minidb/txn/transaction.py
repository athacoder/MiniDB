"""Phase 6/8 — transaction identity, state, and the begin/commit/abort lifecycle."""
import itertools
import logging
import threading
from dataclasses import dataclass, field
from enum import IntEnum

from ..errors import TransactionAbortedError, TransactionError
from ..wal.log_record import LogRecord, LogRecordType

logger = logging.getLogger("minidb.txn")


class TransactionState(IntEnum):
    ACTIVE = 1
    COMMITTED = 2
    ABORTED = 3


@dataclass
class Transaction:
    txn_id: int
    state: TransactionState = TransactionState.ACTIVE
    last_lsn: int = 0                                  # tail of this txn's prevLSN chain
    locks: set = field(default_factory=set)            # resources held, released at commit/abort
    undo_records: list = field(default_factory=list)   # its UPDATEs, oldest first, for rollback

    def ensure_active(self) -> None:
        if self.state is not TransactionState.ACTIVE:
            raise TransactionAbortedError(
                f"txn {self.txn_id} is {self.state.name.lower()}, not active"
            )


class TransactionManager:
    """Strict 2PL lifecycle: locks are taken as needed and all released together
    at commit or abort, never earlier."""

    def __init__(self, bpm, log_manager, recovery, lock_manager=None, sync_on_commit=True):
        self.bpm = bpm
        self.log = log_manager
        self.recovery = recovery
        self.lock_manager = lock_manager
        self.sync_on_commit = sync_on_commit
        self._next_id = itertools.count(1)
        self._active: dict[int, Transaction] = {}
        self._lock = threading.Lock()

    @property
    def active(self) -> dict[int, Transaction]:
        with self._lock:
            return dict(self._active)

    def advance_past(self, txn_id: int) -> None:
        """Never hand out an id the log already holds a transaction under."""
        with self._lock:
            self._next_id = itertools.count(max(txn_id + 1, next(self._next_id)))

    def reader(self) -> Transaction:
        """A lock-holding identity for a read made outside any transaction.

        Never logged and never registered: a read changes nothing, so there is
        nothing to redo or undo. The caller releases its locks when done.
        """
        with self._lock:
            return Transaction(txn_id=next(self._next_id))

    def begin(self) -> Transaction:
        with self._lock:
            txn = Transaction(txn_id=next(self._next_id))
            self._active[txn.txn_id] = txn
        txn.last_lsn = self.log.append(
            LogRecord(type=LogRecordType.BEGIN, txn_id=txn.txn_id, prev_lsn=0)
        )
        logger.debug("begin txn %d", txn.txn_id)
        return txn

    def commit(self, txn: Transaction) -> None:
        txn.ensure_active()
        commit_lsn = self.log.append(
            LogRecord(type=LogRecordType.COMMIT, txn_id=txn.txn_id, prev_lsn=txn.last_lsn)
        )
        txn.last_lsn = commit_lsn
        # Force-at-commit: the commit record must be on disk before the caller is
        # told the transaction succeeded. This is what durability actually means.
        if self.sync_on_commit:
            self.log.flush(commit_lsn)
        txn.last_lsn = self.log.append(
            LogRecord(type=LogRecordType.END, txn_id=txn.txn_id, prev_lsn=commit_lsn)
        )
        txn.state = TransactionState.COMMITTED
        txn.undo_records.clear()
        self._finish(txn)
        logger.debug("commit txn %d at lsn %d", txn.txn_id, commit_lsn)

    def abort(self, txn: Transaction) -> None:
        if txn.state is TransactionState.ABORTED:
            return
        if txn.state is TransactionState.COMMITTED:
            raise TransactionError(
                f"txn {txn.txn_id} has already committed and cannot be rolled back"
            )
        txn.last_lsn = self.log.append(
            LogRecord(type=LogRecordType.ABORT, txn_id=txn.txn_id, prev_lsn=txn.last_lsn)
        )
        self.recovery.rollback(txn)
        txn.last_lsn = self.log.append(
            LogRecord(type=LogRecordType.END, txn_id=txn.txn_id, prev_lsn=txn.last_lsn)
        )
        txn.state = TransactionState.ABORTED
        self._finish(txn)
        logger.debug("abort txn %d", txn.txn_id)

    def _finish(self, txn: Transaction) -> None:
        if self.lock_manager is not None:
            self.lock_manager.release_all(txn)
        with self._lock:
            self._active.pop(txn.txn_id, None)
        if self.bpm.current_txn is txn:
            self.bpm.current_txn = None
