"""Phase 5 acceptance: Phases 1-4 must compose under one API, not merely pass
their own unit tests in isolation."""
import random

import pytest

from minidb import MiniDBKV, encode_int_key
from minidb.engine import MAX_VALUE_SIZE
from minidb.errors import StorageError


def test_basic_crud_round_trip(tmp_path):
    with MiniDBKV(str(tmp_path / "kv.db")) as kv:
        assert kv.get(b"missing") is None
        assert kv.delete(b"missing") is False

        kv.put(b"alpha", b"one")
        kv.put(b"beta", b"two")
        assert kv.get(b"alpha") == b"one"
        assert b"alpha" in kv
        assert len(kv) == 2

        kv.put(b"alpha", b"one-updated-and-much-longer")
        assert kv.get(b"alpha") == b"one-updated-and-much-longer"
        assert len(kv) == 2, "overwrite must not create a second entry"

        assert kv.delete(b"alpha") is True
        assert kv.get(b"alpha") is None
        assert len(kv) == 1


def test_data_survives_reopen(tmp_path):
    """The whole point of the project: close the process, reopen, data is still there."""
    path = str(tmp_path / "persist.db")
    expected = {f"key-{i:05d}".encode(): f"value-{i}".encode() * (i % 9 + 1) for i in range(3000)}
    with MiniDBKV(path) as kv:
        for k, v in expected.items():
            kv.put(k, v)

    with MiniDBKV(path) as kv:
        assert len(kv) == len(expected)
        for k, v in expected.items():
            assert kv.get(k) == v
        assert dict(kv.scan()) == expected


def test_scan_is_ordered_and_bounded(tmp_path):
    with MiniDBKV(str(tmp_path / "scan.db")) as kv:
        for i in range(500):
            kv.put(encode_int_key(i), str(i).encode())
        keys = [k for k, _ in kv.scan()]
        assert keys == sorted(keys)
        window = [v for _, v in kv.scan(encode_int_key(100), encode_int_key(104))]
        assert window == [b"100", b"101", b"102", b"103", b"104"]


def test_random_workload_matches_a_dict(tmp_path):
    """Differential test against the obvious in-memory model."""
    rng = random.Random(11)
    model: dict[bytes, bytes] = {}
    with MiniDBKV(str(tmp_path / "fuzz.db"), frames=32) as kv:
        for _ in range(4000):
            key = f"k{rng.randrange(600)}".encode()
            action = rng.random()
            if action < 0.55:
                value = bytes(rng.getrandbits(8) for _ in range(rng.randrange(1, 200)))
                kv.put(key, value)
                model[key] = value
            elif action < 0.8:
                assert kv.delete(key) is (key in model)
                model.pop(key, None)
            else:
                assert kv.get(key) == model.get(key)
        assert dict(kv.scan()) == model


def test_survives_a_pool_far_smaller_than_the_data(tmp_path):
    """Forces continuous eviction, so a dropped dirty page shows up as lost data."""
    with MiniDBKV(str(tmp_path / "tiny.db"), frames=8) as kv:
        for i in range(2000):
            kv.put(encode_int_key(i), b"v" * 300)
        assert len(kv) == 2000
        assert kv.get(encode_int_key(1999)) == b"v" * 300


def test_oversized_value_rejected(tmp_path):
    with MiniDBKV(str(tmp_path / "big.db")) as kv:
        with pytest.raises(StorageError):
            kv.put(b"k", b"x" * (MAX_VALUE_SIZE + 1))


def test_opening_a_foreign_file_is_refused(tmp_path):
    path = tmp_path / "foreign.db"
    path.write_bytes(b"\x00" * 4096)
    with pytest.raises(StorageError):
        MiniDBKV(str(path))
