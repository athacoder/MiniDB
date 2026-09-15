"""Phase 8 — Strict 2PL lock table with wait-for-graph deadlock detection.

Locks are taken as a transaction touches pages and every one is released
together at commit or abort, never earlier. Beyond isolation, that is what
makes the physical undo of Phase 7 sound: while an uncommitted transaction
holds a page exclusively, nobody else can change that page, so the before-image
it logged is still the right thing to write back at undo time. Drop the locking
and a committed transaction's inserts into the same page get erased when an
older loser is rolled back.

A single mutex guards the whole table. The GIL does not help here — "is this
lock free, and if so take it" is a compound operation (spec §17).
"""
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum

from ..config import LOCK_WAIT_TIMEOUT_MS
from ..errors import DeadlockError, LockTimeoutError

logger = logging.getLogger("minidb.txn")


class LockMode(IntEnum):
    SHARED = 1
    EXCLUSIVE = 2


@dataclass
class _Entry:
    mode: LockMode
    holders: set[int] = field(default_factory=set)


class LockManager:
    # ponytail: one mutex over the whole lock table, and page-level granularity
    # rather than record-level. Shard the table or go finer if contention shows up.
    def __init__(self, timeout_ms: int = LOCK_WAIT_TIMEOUT_MS):
        self.timeout = timeout_ms / 1000.0
        self._table: dict[object, _Entry] = {}
        self._waits_for: dict[int, set[int]] = {}   # txn -> the txns blocking it
        self._cv = threading.Condition()

    def _can_grant(self, resource, txn_id: int, mode: LockMode) -> bool:
        entry = self._table.get(resource)
        if entry is None:
            return True
        if entry.holders <= {txn_id}:
            return True          # only us: a re-take, or an upgrade to exclusive
        return mode is LockMode.SHARED and entry.mode is LockMode.SHARED

    def _blockers(self, resource, txn_id: int) -> set[int]:
        entry = self._table.get(resource)
        return set() if entry is None else entry.holders - {txn_id}

    def _has_cycle(self, start: int) -> bool:
        """Depth-first search of the wait-for graph, looking back at `start`."""
        seen, stack = set(), list(self._waits_for.get(start, ()))
        while stack:
            node = stack.pop()
            if node == start:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(self._waits_for.get(node, ()))
        return False

    def acquire(self, txn, resource, mode: LockMode = LockMode.EXCLUSIVE) -> None:
        txn_id = txn.txn_id
        # Already held strongly enough, as it is for every page a scan or a tree
        # descent revisits. Safe without the mutex: while this txn is a holder no
        # other txn can make the lock exclusive, and only this txn upgrades it.
        entry = self._table.get(resource)
        if entry is not None and txn_id in entry.holders and (
            mode is LockMode.SHARED or entry.mode is LockMode.EXCLUSIVE
        ):
            return
        with self._cv:
            deadline = time.monotonic() + self.timeout
            while not self._can_grant(resource, txn_id, mode):
                blockers = self._blockers(resource, txn_id)
                self._waits_for[txn_id] = blockers
                if self._has_cycle(txn_id):
                    self._waits_for.pop(txn_id, None)
                    logger.debug("deadlock: aborting txn %d", txn_id)
                    raise DeadlockError(
                        f"txn {txn_id} would deadlock waiting on {resource!r}"
                    )
                logger.debug("txn %d waiting for %r held by %s", txn_id, resource, sorted(blockers))
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._cv.wait(remaining):
                    if not self._can_grant(resource, txn_id, mode):
                        self._waits_for.pop(txn_id, None)
                        raise LockTimeoutError(
                            f"txn {txn_id} timed out waiting for {resource!r}, "
                            f"held by txn {', '.join(map(str, sorted(blockers)))}"
                        )
            self._waits_for.pop(txn_id, None)

            entry = self._table.get(resource)
            if entry is None:
                self._table[resource] = _Entry(mode=mode, holders={txn_id})
            else:
                entry.holders.add(txn_id)
                if mode is LockMode.EXCLUSIVE:
                    entry.mode = LockMode.EXCLUSIVE   # upgrade; we are the sole holder
            txn.locks.add(resource)
            logger.debug("txn %d acquired %s on %r", txn_id, mode.name, resource)

    def release_all(self, txn) -> None:
        """Strict 2PL: every lock goes at once, at commit or abort."""
        with self._cv:
            if txn.locks:
                logger.debug("txn %d released %d locks", txn.txn_id, len(txn.locks))
            for resource in txn.locks:
                entry = self._table.get(resource)
                if entry is None:
                    continue
                entry.holders.discard(txn.txn_id)
                if not entry.holders:
                    del self._table[resource]
            txn.locks.clear()
            self._waits_for.pop(txn.txn_id, None)
            self._cv.notify_all()

    def holders(self, resource) -> set[int]:
        """Test/debug helper."""
        with self._cv:
            entry = self._table.get(resource)
            return set(entry.holders) if entry else set()
