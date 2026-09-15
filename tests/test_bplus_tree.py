import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from minidb.errors import BTreeError, DuplicateKeyError
from minidb.index import bplus_tree
from minidb.index.bplus_tree import (
    INTERNAL_SLOT_SIZE,
    LEAF_SLOT_SIZE,
    MAX_KEY_SIZE,
    MIN_USED,
    BPlusTree,
    _decode,
    _extra,
    _used,
    decode_int_key,
    encode_int_key,
)
from minidb.storage.buffer_pool import BufferPoolManager
from minidb.storage.disk_manager import DiskManager
from minidb.storage.page import PageType
from minidb.types import INVALID_PAGE_ID


def make_tree(tmp_path, name="t.db", frames=64):
    dm = DiskManager(str(tmp_path / name))
    return BPlusTree(BufferPoolManager(dm, num_frames=frames)), dm


def check_invariants(tree: BPlusTree) -> list[bytes]:
    """Walk the whole tree, assert every structural invariant, return keys in leaf order."""
    leaf_depths: list[int] = []
    leaves: list[int] = []

    def walk(page_id: int, depth: int, low: bytes | None, high: bytes | None) -> None:
        page = tree.bpm.fetch_page(page_id)
        try:
            entries = _decode(page)
            is_leaf = page.page_type == PageType.BTREE_LEAF
            is_root = page_id == tree.root_page_id
            keys = [k for k, _ in entries]

            assert keys == sorted(keys), f"page {page_id}: keys out of order"
            assert len(set(keys)) == len(keys), f"page {page_id}: duplicate keys"
            for k in keys:
                assert low is None or k >= low, f"page {page_id}: key {k!r} below its subtree bound"
                assert high is None or k < high, f"page {page_id}: key {k!r} above its subtree bound"

            if not is_root:
                slot = LEAF_SLOT_SIZE if is_leaf else INTERNAL_SLOT_SIZE
                assert _used(entries, slot) >= bplus_tree.MIN_USED, (
                    f"{'leaf' if is_leaf else 'internal'} page {page_id}: "
                    f"{_used(entries, slot)} bytes used is below minimum occupancy "
                    f"{bplus_tree.MIN_USED}"
                )
            if is_leaf:
                leaf_depths.append(depth)
                leaves.append(page_id)
                return

            assert entries, f"internal page {page_id} has no separators"
            children = [_extra(page)] + [c for _, c in entries]
            bounds = [low] + keys + [high]
            for i, child in enumerate(children):
                walk(child, depth + 1, bounds[i], bounds[i + 1])
        finally:
            tree.bpm.unpin_page(page_id, is_dirty=False)

    walk(tree.root_page_id, 0, None, None)
    assert len(set(leaf_depths)) == 1, f"leaves sit at differing depths: {set(leaf_depths)}"

    # The leaf chain must visit exactly the leaves the descent found, in the same order.
    chained, page_id = [], leaves[0]
    while page_id != INVALID_PAGE_ID:
        chained.append(page_id)
        page = tree.bpm.fetch_page(page_id)
        nxt = _extra(page)
        tree.bpm.unpin_page(page_id, is_dirty=False)
        page_id = nxt
    assert chained == leaves, "next_leaf chain does not match the tree's leaf order"

    return [k for k, _ in tree.range_scan()]


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    ops=st.lists(
        st.tuples(st.booleans(), st.integers(min_value=0, max_value=400)),
        min_size=1,
        max_size=400,
    )
)
def test_random_insert_delete_sequences_preserve_invariants(tmp_path_factory, ops):
    """Acceptance: after any insert/delete sequence the scan yields exactly the live
    keys in sorted order, and every non-root node meets minimum occupancy."""
    tree, dm = make_tree(tmp_path_factory.mktemp("bt"))
    model: dict[bytes, tuple[int, int]] = {}
    try:
        for is_insert, n in ops:
            key = encode_int_key(n)
            if is_insert:
                if key in model:
                    with pytest.raises(DuplicateKeyError):
                        tree.insert(key, (n, 0))
                else:
                    tree.insert(key, (n, 0))
                    model[key] = (n, 0)
            else:
                if key in model:
                    tree.delete(key)
                    del model[key]
                else:
                    with pytest.raises(BTreeError):
                        tree.delete(key)
            assert check_invariants(tree) == sorted(model)

        for key, rid in model.items():
            assert tree.search(key) == rid
    finally:
        dm.close()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    keys=st.lists(
        st.binary(min_size=0, max_size=MAX_KEY_SIZE), min_size=1, max_size=120, unique=True
    )
)
def test_variable_length_keys_stay_ordered_and_occupied(tmp_path_factory, keys):
    """Skewed key sizes are what break byte-based split/merge thresholds."""
    tree, dm = make_tree(tmp_path_factory.mktemp("bt"))
    try:
        for i, k in enumerate(keys):
            tree.insert(k, (i, 0))
        assert check_invariants(tree) == sorted(keys)
        for k in keys[::2]:
            tree.delete(k)
        assert check_invariants(tree) == sorted(set(keys) - set(keys[::2]))
    finally:
        dm.close()


def test_large_random_workload_survives_churn(tmp_path):
    """Enough volume to force multi-level splits, merges, borrows and a root collapse."""
    tree, dm = make_tree(tmp_path, frames=128)
    rng = random.Random(7)
    model = {}
    try:
        for _ in range(4000):
            n = rng.randrange(1500)
            key = encode_int_key(n)
            if key in model:
                tree.delete(key)
                del model[key]
            else:
                tree.insert(key, (n, n % 7))
                model[key] = (n, n % 7)
        assert check_invariants(tree) == sorted(model)

        for key in sorted(model):  # drain it completely; exercises root collapse
            tree.delete(key)
        assert check_invariants(tree) == []
        assert tree.search(encode_int_key(1)) is None
    finally:
        dm.close()


def test_range_scan_bounds_are_inclusive(tmp_path):
    tree, dm = make_tree(tmp_path)
    try:
        for i in range(0, 200, 2):
            tree.insert(encode_int_key(i), (i, 0))
        got = [decode_int_key(k) for k, _ in tree.range_scan(encode_int_key(40), encode_int_key(60))]
        assert got == list(range(40, 61, 2))
        # bounds that fall between stored keys
        got = [decode_int_key(k) for k, _ in tree.range_scan(encode_int_key(41), encode_int_key(59))]
        assert got == list(range(42, 59, 2))
        assert len(list(tree.range_scan(encode_int_key(500), None))) == 0
    finally:
        dm.close()


def test_int_key_encoding_is_order_preserving():
    values = [-(1 << 62), -5000, -1, 0, 1, 5000, (1 << 62)]
    assert [encode_int_key(v) for v in values] == sorted(encode_int_key(v) for v in values)
    assert [decode_int_key(encode_int_key(v)) for v in values] == values


def test_update_repoints_key_without_changing_shape(tmp_path):
    tree, dm = make_tree(tmp_path)
    try:
        for i in range(300):
            tree.insert(encode_int_key(i), (i, 0))
        tree.update(encode_int_key(150), (999, 3))
        assert tree.search(encode_int_key(150)) == (999, 3)
        assert check_invariants(tree) == sorted(encode_int_key(i) for i in range(300))
        with pytest.raises(BTreeError):
            tree.update(encode_int_key(9999), (0, 0))
    finally:
        dm.close()


def test_oversized_key_rejected(tmp_path):
    tree, dm = make_tree(tmp_path)
    try:
        with pytest.raises(BTreeError):
            tree.insert(b"x" * (MAX_KEY_SIZE + 1), (0, 0))
    finally:
        dm.close()


def test_tree_survives_reopen(tmp_path):
    path = str(tmp_path / "persist.db")
    dm = DiskManager(path)
    bpm = BufferPoolManager(dm, num_frames=32)
    tree = BPlusTree(bpm)
    meta = tree.meta_page_id
    for i in range(1000):
        tree.insert(encode_int_key(i), (i, 1))
    bpm.close()
    dm.close()

    dm2 = DiskManager(path)
    tree2 = BPlusTree(BufferPoolManager(dm2, num_frames=32), meta_page_id=meta)
    assert check_invariants(tree2) == sorted(encode_int_key(i) for i in range(1000))
    assert tree2.search(encode_int_key(742)) == (742, 1)
    dm2.close()


# -------------------------------------------------------------- small nodes
#
# Shrinking node capacity builds deep trees out of a few thousand keys, which is
# what it takes to reach the rarer structural paths in a test that runs quickly.

SMALL_CAPACITY = 1200


@pytest.fixture
def small_nodes(monkeypatch):
    monkeypatch.setattr(bplus_tree, "CAPACITY", SMALL_CAPACITY)
    monkeypatch.setattr(bplus_tree, "MIN_USED", (SMALL_CAPACITY - 2 * bplus_tree.MAX_ENTRY) // 2)


def _root(tree):
    page = tree.bpm.fetch_page(tree.root_page_id)
    try:
        return page.page_type, _decode(page)
    finally:
        tree.bpm.unpin_page(tree.root_page_id, is_dirty=False)


def test_a_borrow_that_lengthens_a_separator_splits_a_full_parent(tmp_path, small_nodes):
    """Borrowing rewrites the parent's separator, and with variable-length keys the
    new one can be longer. A nearly full parent then has to split — during a delete."""
    tree, dm = make_tree(tmp_path, frames=256)
    try:
        n = 0
        while True:   # short sequential keys, until the root is internal and nearly full
            tree.insert(encode_int_key(n), (n, 0))
            n += 1
            kind, entries = _root(tree)
            if kind == PageType.BTREE_INTERNAL and \
                    _used(entries, INTERNAL_SLOT_SIZE) > SMALL_CAPACITY - 200:
                break

        # The second leaf's right sibling starts at `sep`. Put a long key just after
        # it, then drain the second leaf until it borrows that sibling's first entry.
        sep = entries[1][0]
        long_key = sep + b"\xff" * (MAX_KEY_SIZE - len(sep))
        tree.insert(long_key, (0, 1))
        start, stop = decode_int_key(entries[0][0]), decode_int_key(sep)
        live = {encode_int_key(k) for k in range(n)} | {long_key}
        for k in range(start, start + 25):
            tree.delete(encode_int_key(k))
            live.discard(encode_int_key(k))
            nearby = [key for key in live if start <= decode_int_key(key[:8]) <= stop + 50]
            assert all(tree.search(key) is not None for key in nearby), \
                f"a live key became unreachable after deleting {k}"

        _kind, entries = _root(tree)
        child = tree.bpm.fetch_page(entries[0][1])
        grew = child.page_type == PageType.BTREE_INTERNAL
        tree.bpm.unpin_page(entries[0][1], is_dirty=False)
        assert grew, "the parent never split, so the path under test did not run"
        assert check_invariants(tree) == sorted(live)
    finally:
        dm.close()


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    ops=st.lists(
        st.tuples(st.booleans(), st.integers(min_value=0, max_value=10_000),
                  st.sampled_from([2, 8, 64, MAX_KEY_SIZE])),
        min_size=1,
        max_size=300,
    )
)
def test_small_nodes_with_mixed_key_sizes_keep_every_invariant(tmp_path_factory, small_nodes, ops):
    """Long and short keys interleaved are what make node sizes swing, and what
    stress the byte-based split, borrow and merge thresholds."""
    tree, dm = make_tree(tmp_path_factory.mktemp("small"), frames=128)
    model: dict[bytes, tuple[int, int]] = {}
    try:
        for is_insert, n, size in ops:
            if is_insert or not model:
                key = (n % 1000).to_bytes(2, "big") + b"\x01" * (size - 2)
                if key not in model:
                    tree.insert(key, (n % 1000, size))
                    model[key] = (n % 1000, size)
            else:
                key = sorted(model)[n % len(model)]
                tree.delete(key)
                del model[key]
            # After every operation, not only at the end: a later insert can refill
            # an underfull node and hide the operation that left it that way.
            assert check_invariants(tree) == sorted(model)
        assert all(tree.search(key) == rid for key, rid in model.items())
    finally:
        dm.close()
