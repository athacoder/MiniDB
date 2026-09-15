"""Phase 8 acceptance: named anomalies, not just "the final state looks right"."""
import threading
import time

import pytest

from minidb import MiniDBKV
from minidb.errors import (
    DeadlockError,
    LockTimeoutError,
    TransactionAbortedError,
    TransactionError,
)
from minidb.txn.lock_manager import LockManager, LockMode
from minidb.txn.transaction import Transaction, TransactionState


# ------------------------------------------------------------- lock manager

def test_shared_locks_coexist_but_exclusive_does_not():
    lm = LockManager(timeout_ms=50)
    t1, t2, t3 = Transaction(1), Transaction(2), Transaction(3)
    lm.acquire(t1, "page:1", LockMode.SHARED)
    lm.acquire(t2, "page:1", LockMode.SHARED)
    assert lm.holders("page:1") == {1, 2}

    with pytest.raises(LockTimeoutError):
        lm.acquire(t3, "page:1", LockMode.EXCLUSIVE)

    lm.release_all(t1)
    lm.release_all(t2)
    lm.acquire(t3, "page:1", LockMode.EXCLUSIVE)
    assert lm.holders("page:1") == {3}


def test_exclusive_lock_blocks_everyone_else():
    lm = LockManager(timeout_ms=50)
    t1, t2 = Transaction(1), Transaction(2)
    lm.acquire(t1, "p", LockMode.EXCLUSIVE)
    with pytest.raises(LockTimeoutError):
        lm.acquire(t2, "p", LockMode.SHARED)
    lm.release_all(t1)
    lm.acquire(t2, "p", LockMode.SHARED)


def test_sole_holder_may_upgrade_and_retake():
    lm = LockManager(timeout_ms=50)
    t1 = Transaction(1)
    lm.acquire(t1, "p", LockMode.SHARED)
    lm.acquire(t1, "p", LockMode.EXCLUSIVE)   # upgrade
    lm.acquire(t1, "p", LockMode.EXCLUSIVE)   # re-take is a no-op
    assert lm.holders("p") == {1}


def test_strict_2pl_releases_everything_at_once():
    lm = LockManager(timeout_ms=50)
    t1 = Transaction(1)
    for i in range(5):
        lm.acquire(t1, f"p{i}", LockMode.EXCLUSIVE)
    assert len(t1.locks) == 5
    lm.release_all(t1)
    assert t1.locks == set()
    assert all(lm.holders(f"p{i}") == set() for i in range(5))


def test_deadlock_is_detected_rather_than_hanging_forever():
    """T1 holds A wants B, T2 holds B wants A — the cycle §17 warns hangs at 1am."""
    lm = LockManager(timeout_ms=5000)   # long enough that a timeout would not save us
    t1, t2 = Transaction(1), Transaction(2)
    lm.acquire(t1, "A")
    lm.acquire(t2, "B")

    errors = []

    def grab(txn, resource):
        try:
            lm.acquire(txn, resource)
        except Exception as exc:
            errors.append(type(exc))

    th1 = threading.Thread(target=grab, args=(t1, "B"))
    th2 = threading.Thread(target=grab, args=(t2, "A"))
    th1.start()
    time.sleep(0.1)   # let t1 register as waiting before t2 closes the cycle
    th2.start()
    th1.join(10)
    th2.join(10)
    assert not th1.is_alive() and not th2.is_alive(), "deadlock hung instead of aborting"
    assert DeadlockError in errors, f"expected a deadlock abort, got {errors}"


# ---------------------------------------------------------- named anomalies

def test_dirty_read_is_prevented(tmp_path):
    """T1 writes x and does not commit; T2 must never observe that value."""
    with MiniDBKV(str(tmp_path / "dirty.db"), lock_timeout_ms=100) as kv:
        kv.put(b"x", b"clean")
        t1 = kv.begin()
        kv.put(b"x", b"dirty", txn=t1)

        t2 = kv.begin()
        with pytest.raises(LockTimeoutError):
            kv.get(b"x", txn=t2)   # blocked by T1's exclusive lock, not served stale

        kv.abort(t1)
        assert kv.get(b"x", txn=t2) == b"clean"
        kv.commit(t2)


def test_lost_update_is_prevented(tmp_path):
    """The classic interleaving: T1 reads x, T2 reads x, T1 writes, T2 writes.

    Under 2PL the second writer cannot proceed while the first holds the row, so
    the schedule either serializes or one transaction is aborted — never both
    writing over a value each read before the other's update.
    """
    with MiniDBKV(str(tmp_path / "lost.db"), lock_timeout_ms=100) as kv:
        kv.put(b"x", b"0")
        t1, t2 = kv.begin(), kv.begin()
        assert kv.get(b"x", txn=t1) == b"0"
        assert kv.get(b"x", txn=t2) == b"0"

        # Both hold the page shared; neither can upgrade while the other reads.
        with pytest.raises((LockTimeoutError, DeadlockError)):
            kv.put(b"x", b"1", txn=t1)
        kv.abort(t1)

        kv.put(b"x", b"2", txn=t2)   # now unobstructed
        kv.commit(t2)
        assert kv.get(b"x") == b"2"


def test_concurrent_increments_never_lose_a_write(tmp_path):
    """Acceptance: N threads, mixed read/write transactions, no lost updates."""
    with MiniDBKV(str(tmp_path / "inc.db"), frames=64, lock_timeout_ms=2000) as kv:
        kv.put(b"counter", b"0")
        committed = []
        lock = threading.Lock()

        def bump(times: int) -> None:
            for _ in range(times):
                for _attempt in range(50):
                    txn = kv.begin()
                    try:
                        current = int(kv.get(b"counter", txn=txn))
                        kv.put(b"counter", str(current + 1).encode(), txn=txn)
                        kv.commit(txn)
                    except (LockTimeoutError, DeadlockError, TransactionAbortedError):
                        kv.abort(txn)
                        continue
                    with lock:
                        committed.append(1)
                    break

        threads = [threading.Thread(target=bump, args=(15,)) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        assert all(not t.is_alive() for t in threads), "a thread hung on a lock"

        final = int(kv.get(b"counter"))
        assert final == len(committed), (
            f"counter is {final} after {len(committed)} committed increments — "
            "at least one update was lost"
        )
        assert final > 0


def test_committed_transaction_cannot_be_reused(tmp_path):
    with MiniDBKV(str(tmp_path / "reuse.db")) as kv:
        txn = kv.begin()
        kv.put(b"a", b"1", txn=txn)
        kv.commit(txn)
        assert txn.state is TransactionState.COMMITTED
        with pytest.raises(TransactionAbortedError):
            kv.put(b"b", b"2", txn=txn)


def test_locks_are_released_on_commit_and_abort(tmp_path):
    with MiniDBKV(str(tmp_path / "rel.db"), lock_timeout_ms=100) as kv:
        kv.put(b"k", b"v")
        t1 = kv.begin()
        kv.put(b"k", b"v2", txn=t1)
        assert t1.locks, "a write took no locks at all"
        kv.commit(t1)
        assert t1.locks == set()

        t2 = kv.begin()
        kv.put(b"k", b"v3", txn=t2)   # would block if t1 still held its locks
        kv.abort(t2)
        assert t2.locks == set()
        assert kv.get(b"k") == b"v2"


# -------------------------------------------------------- lifecycle misuse

def test_aborting_a_committed_transaction_is_refused(tmp_path):
    with MiniDBKV(str(tmp_path / "late.db")) as kv:
        txn = kv.begin()
        kv.put(b"a", b"1", txn=txn)
        kv.commit(txn)
        with pytest.raises(TransactionError, match="already committed"):
            kv.abort(txn)
        assert kv.get(b"a") == b"1", "abort after commit rolled back committed data"


def test_a_finished_transaction_cannot_read_and_so_cannot_leak_locks(tmp_path):
    with MiniDBKV(str(tmp_path / "leak.db"), lock_timeout_ms=100) as kv:
        kv.put(b"a", b"1")
        txn = kv.begin()
        kv.commit(txn)
        with pytest.raises(TransactionAbortedError):
            kv.get(b"a", txn=txn)
        kv.put(b"b", b"2")    # would time out had that read kept its locks


def test_a_read_outside_a_transaction_never_sees_uncommitted_data(tmp_path):
    with MiniDBKV(str(tmp_path / "iso.db"), lock_timeout_ms=100) as kv:
        kv.put(b"x", b"committed")
        writer = kv.begin()
        kv.put(b"x", b"uncommitted", txn=writer)
        with pytest.raises(LockTimeoutError):
            kv.get(b"x")              # waits for the writer rather than reading its change
        kv.commit(writer)
        assert kv.get(b"x") == b"uncommitted"
        assert not kv.locks._table, "a read kept its locks after returning"


def test_a_failed_write_aborts_the_transaction_it_ran_in(tmp_path):
    with MiniDBKV(str(tmp_path / "stmt.db"), lock_timeout_ms=100) as kv:
        kv.put(b"x", b"0")
        blocker = kv.begin()
        kv.put(b"x", b"blocker", txn=blocker)

        txn = kv.begin()
        with pytest.raises((LockTimeoutError, DeadlockError)):
            kv.put(b"y", b"half", txn=txn)
        assert txn.state is TransactionState.ABORTED
        with pytest.raises(TransactionAbortedError):
            kv.put(b"z", b"1", txn=txn)
        kv.abort(blocker)
        assert kv.get(b"y") is None
