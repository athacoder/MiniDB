"""The Phase 7 headline demo: kill the process mid-write, restart, lose nothing.

    python scripts/crash_demo.py
    python scripts/crash_demo.py --seconds 5

A child process commits transactions in a loop. After each commit returns it
appends that key to a witness file and fsyncs it, so the witness is an
independent record of what the engine *promised* was durable — built outside
the engine, so it cannot be wrong in the same way the engine might be.

It then opens one more transaction, writes under it, forces those dirty pages
out to disk, and never commits. The child is killed outright: no signal
handler, no graceful shutdown, exactly what `kill -9` does.

On restart, recovery has to show both halves of durability:

  * every witnessed key present, with the right value   (redo: nothing committed was lost)
  * the poison key gone                                 (undo: nothing uncommitted leaked)

and the store must still be structurally sound — every index entry resolving to
a live heap record — and still writable.

Note that the poison transaction is opened only after the committed stream ends.
Under Strict 2PL it holds page locks until it finishes, so a long-lived
uncommitted transaction genuinely does block writers to those pages. That is
also what makes the physical undo correct: nobody else can modify a page whose
before-image an uncommitted transaction is still relying on.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minidb import MiniDBKV, decode_int_key, encode_int_key  # noqa: E402

POISON_KEY = b"poison-never-committed"


def value_for(i: int) -> bytes:
    return b"value-%d" % i


def worker(db_path: str, witness_path: str, seconds: float) -> None:
    """Commit for a while, then hold an uncommitted transaction open until killed."""
    kv = MiniDBKV(db_path, frames=64)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    witness = os.open(witness_path, flags, 0o644)

    deadline = time.monotonic() + seconds
    i = 0
    while time.monotonic() < deadline:
        kv.put(encode_int_key(i), value_for(i))   # auto-commit: forces the log
        os.write(witness, b"%d\n" % i)
        os.fsync(witness)                          # only now is it a kept promise
        i += 1
    os.close(witness)

    doomed = kv.begin()
    kv.put(POISON_KEY, b"x" * 200, txn=doomed)
    kv.bpm.flush_all()   # steal: push the uncommitted page to disk so undo must run
    while True:
        time.sleep(0.05)


def verify(db_path: str, witnessed: list[int]) -> bool:
    started = time.time()
    with MiniDBKV(db_path, frames=64) as kv:
        recovery_ms = (time.time() - started) * 1000
        lost = [i for i in witnessed if kv.get(encode_int_key(i)) != value_for(i)]
        leaked = kv.get(POISON_KEY)

        # Walking every key end to end proves index and heap still agree: a
        # dangling index entry raises rather than returning a wrong answer.
        rows = list(kv.scan(encode_int_key(0)))
        extra = sorted({decode_int_key(k) for k, _ in rows} - set(witnessed))

        kv.put(b"post-recovery", b"still writable")
        writable = kv.get(b"post-recovery") == b"still writable"

    print(f"  recovery took                    {recovery_ms:.0f} ms")
    print(f"  committed transactions lost      {len(lost)}")
    print(f"  uncommitted data leaked through  {'YES' if leaked else 'no'}")
    print(f"  index/heap consistent            yes ({len(rows)} rows walked)")
    print(f"  writable after recovery          {'yes' if writable else 'NO'}")
    if extra:
        print(f"  present but unwitnessed          {len(extra)} "
              f"(committed after the witness's last fsync - allowed)")
    return not lost and leaked is None and writable


def run(db_path: str, witness_path: str, seconds: float) -> int:
    child = subprocess.Popen(
        [sys.executable, __file__, "--worker", db_path, witness_path, str(seconds)]
    )
    time.sleep(seconds + 1.0)   # let it reach the uncommitted transaction
    if child.poll() is not None:
        print(f"FAIL: the worker exited on its own with code {child.returncode}")
        return 1
    child.kill()                 # TerminateProcess / SIGKILL: no cleanup whatsoever
    child.wait()

    witnessed = [int(line) for line in Path(witness_path).read_text().split()]
    print(f"\nkilled the process after {seconds:.1f}s of writes")
    print(f"  transactions it reported committed: {len(witnessed)}\n")
    if not witnessed:
        print("FAIL: the worker committed nothing; give it more time")
        return 1

    ok = verify(db_path, witnessed)
    print("\nPASS - zero data loss, zero uncommitted leakage" if ok else "\nFAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, metavar=("DB", "WITNESS", "SECS"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--seconds", type=float, default=3.0,
                        help="how long to commit before the kill (default: 3)")
    parser.add_argument("--dir", default=None, help="where to put the database")
    args = parser.parse_args()

    if args.worker:
        db, witness, secs = args.worker
        worker(db, witness, float(secs))
        return 0

    target = Path(args.dir) if args.dir else Path(__file__).resolve().parent.parent / "demo_data"
    target.mkdir(parents=True, exist_ok=True)
    for leftover in target.glob("crash.*"):
        leftover.unlink()
    return run(str(target / "crash.db"), str(target / "crash.witness"), args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
