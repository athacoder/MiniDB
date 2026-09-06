"""The "wow" test: kill a real process mid-workload and prove nothing was lost.

Unlike the simulated crashes in test_recovery.py, this one kills an actual OS
process with no chance to clean up, and checks the result against a witness
file the child fsynced independently of the engine.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from minidb import MiniDBKV, encode_int_key

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "crash_demo.py"


def test_crash_demo_script_reports_zero_data_loss(tmp_path):
    """Runs the same script used for the live demo, so the demo cannot rot."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--seconds", "1.5", "--dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "committed transactions lost      0" in result.stdout
    assert "uncommitted data leaked through  no" in result.stdout


@pytest.mark.parametrize("kill_after", [0.4, 0.9, 1.6])
def test_killed_at_various_points_never_loses_committed_work(tmp_path, kill_after):
    """SIGKILL at several points in the workload; committed work must survive each."""
    from scripts.crash_demo import value_for  # noqa: PLC0415

    db = str(tmp_path / f"k{kill_after}.db")
    witness = tmp_path / f"k{kill_after}.witness"
    child = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--worker", db, str(witness), "600"]
    )
    try:
        child.wait(timeout=kill_after)
        pytest.fail(f"worker exited early with {child.returncode}")
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()

    if not witness.exists() or not witness.read_text().split():
        pytest.skip("worker had not committed anything before the kill")
    witnessed = [int(line) for line in witness.read_text().split()]

    with MiniDBKV(db, frames=64) as kv:
        for i in witnessed:
            assert kv.get(encode_int_key(i)) == value_for(i), f"lost committed key {i}"
        # A full walk proves the index and heap still agree after recovery.
        rows = list(kv.scan(encode_int_key(0)))
        assert len(rows) >= len(witnessed)
        kv.put(b"after", b"ok")
        assert kv.get(b"after") == b"ok"
