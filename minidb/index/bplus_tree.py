"""Phase 4 — B+Tree over the buffer pool, mapping ordered byte keys to RIDs.

Node layout after the canonical 21-byte header (§9.1):

    [21] uint32   leaf: next_leaf_page_id | internal: leftmost_child | meta: root_page_id
    [25] slot directory, growing ->
         ... free space ...
         <- key bytes, growing back from the end of the page

Keys are arbitrary byte strings ordered lexicographically, so the same tree
serves the KV store and, later, INTEGER/TEXT SQL indexes (integers are stored
big-endian with a flipped sign bit, which makes byte order match numeric order).

Occupancy: because keys are variable length, "half full" is measured in bytes,
not key count. MIN_USED is set low enough that a merge of two underflowing
nodes plus the separator pulled down from the parent always fits in one page —
see the derivation next to its definition.
"""
import bisect
import logging
import struct
from contextlib import contextmanager
from typing import Iterator

from ..config import PAGE_SIZE
from ..errors import BTreeError, DuplicateKeyError
from ..storage.buffer_pool import BufferPoolManager
from ..storage.page import HEADER_SIZE, PageType
from ..types import INVALID_PAGE_ID, RID

logger = logging.getLogger("minidb.index")

OFF_EXTRA = HEADER_SIZE            # 21
BODY_START = OFF_EXTRA + 4         # 25
CAPACITY = PAGE_SIZE - BODY_START  # 4071 usable bytes per node

LEAF_SLOT = "<HHIH"                # key_offset, key_len, rid_page, rid_slot
LEAF_SLOT_SIZE = struct.calcsize(LEAF_SLOT)          # 10
INTERNAL_SLOT = "<HHI"             # key_offset, key_len, child_page_id
INTERNAL_SLOT_SIZE = struct.calcsize(INTERNAL_SLOT)  # 8

MAX_KEY_SIZE = 256
MAX_ENTRY = MAX_KEY_SIZE + LEAF_SLOT_SIZE  # 266, the larger of the two slot kinds

# A node underflows below MIN_USED bytes. Merging an underflowing node with a
# sibling that could not spare an entry costs at most
#     MIN_USED + (MIN_USED + MAX_ENTRY) + MAX_ENTRY = 2*MIN_USED + 2*MAX_ENTRY
# so MIN_USED = (CAPACITY - 2*MAX_ENTRY)//2 makes every merge fit by construction.
MIN_USED = (CAPACITY - 2 * MAX_ENTRY) // 2


def encode_int_key(value: int) -> bytes:
    """Order-preserving 8-byte encoding: byte order matches numeric order."""
    return ((value + (1 << 63)) & ((1 << 64) - 1)).to_bytes(8, "big")


def decode_int_key(key: bytes) -> int:
    return int.from_bytes(key, "big") - (1 << 63)


def _extra(page) -> int:
    return struct.unpack_from("<I", page.data, OFF_EXTRA)[0]


def _set_extra(page, value: int) -> None:
    struct.pack_into("<I", page.data, OFF_EXTRA, value)


def _used(entries, slot_size: int) -> int:
    return sum(slot_size + len(k) for k, _ in entries)


def _decode(page) -> list:
    """Entries as (key, value): value is a RID on leaves, a child page id inside."""
    if page.page_type == PageType.BTREE_LEAF:
        fmt, size = LEAF_SLOT, LEAF_SLOT_SIZE
    else:
        fmt, size = INTERNAL_SLOT, INTERNAL_SLOT_SIZE
    out = []
    for i in range(page.slot_count):
        fields = struct.unpack_from(fmt, page.data, BODY_START + i * size)
        key = bytes(page.data[fields[0]:fields[0] + fields[1]])
        value = (fields[2], fields[3]) if size == LEAF_SLOT_SIZE else fields[2]
        out.append((key, value))
    return out


def _encode(page, entries) -> bool:
    """Rewrite the node densely. False (page untouched) if the entries do not fit."""
    is_leaf = page.page_type == PageType.BTREE_LEAF
    fmt, size = (LEAF_SLOT, LEAF_SLOT_SIZE) if is_leaf else (INTERNAL_SLOT, INTERNAL_SLOT_SIZE)
    if _used(entries, size) > CAPACITY:
        return False
    # ponytail: whole-node decode/encode per mutation instead of in-place slot
    # shifting — O(fanout) memcpy, invisible next to the page I/O it replaces.
    page.data[BODY_START:PAGE_SIZE] = bytes(PAGE_SIZE - BODY_START)
    ptr = PAGE_SIZE
    for i, (key, value) in enumerate(entries):
        ptr -= len(key)
        page.data[ptr:ptr + len(key)] = key
        if is_leaf:
            struct.pack_into(fmt, page.data, BODY_START + i * size, ptr, len(key), *value)
        else:
            struct.pack_into(fmt, page.data, BODY_START + i * size, ptr, len(key), value)
    page.slot_count = len(entries)
    page.free_space_ptr = ptr
    return True


def _straddle_index(entries, slot_size: int) -> int:
    """Index of the entry whose bytes straddle the node's midpoint.

    Splitting around it keeps each half within one entry of half the bytes, which
    is what keeps both above MIN_USED. On an internal split that entry is the one
    pushed up, so the halves are measured without it; choosing the entry after it
    instead could leave the right half short by as much as two entries.
    """
    sizes = [slot_size + len(k) for k, _ in entries]
    half, acc = sum(sizes) / 2, 0
    for i, size in enumerate(sizes):
        acc += size
        if acc > half:
            return i
    return len(entries) - 1


class _Pin:
    __slots__ = ("page", "dirty")

    def __init__(self, page):
        self.page = page
        self.dirty = False


class BPlusTree:
    """Unique-key B+Tree. Identity is its meta page, whose id never changes.

    The root page id lives in that meta page rather than in the caller's hands,
    so a root split or collapse cannot leave a caller holding a stale root.
    """

    def __init__(self, bpm: BufferPoolManager, meta_page_id: int | None = None):
        self.bpm = bpm
        if meta_page_id is None:
            meta = bpm.new_page()
            self.meta_page_id = meta.page_id
            root = bpm.new_page()
            root.page_type = PageType.BTREE_LEAF
            root.slot_count = 0
            root.free_space_ptr = PAGE_SIZE
            _set_extra(root, INVALID_PAGE_ID)
            bpm.unpin_page(root.page_id, is_dirty=True)
            meta.page_type = PageType.CATALOG
            _set_extra(meta, root.page_id)
            bpm.unpin_page(meta.page_id, is_dirty=True)
        else:
            self.meta_page_id = meta_page_id

    @contextmanager
    def _pin(self, page_id: int):
        holder = _Pin(self.bpm.fetch_page(page_id))
        try:
            yield holder
        finally:
            self.bpm.unpin_page(page_id, holder.dirty)

    @property
    def root_page_id(self) -> int:
        with self._pin(self.meta_page_id) as p:
            return _extra(p.page)

    def _set_root(self, page_id: int) -> None:
        with self._pin(self.meta_page_id) as p:
            _set_extra(p.page, page_id)
            p.dirty = True

    def _new_node(self, page_type: PageType, extra: int):
        page = self.bpm.new_page()
        page.page_type = page_type
        page.slot_count = 0
        page.free_space_ptr = PAGE_SIZE
        _set_extra(page, extra)
        return page

    @staticmethod
    def _child_index(entries, key: bytes) -> int:
        """0 selects the leftmost child; i selects the child of entries[i-1]."""
        return bisect.bisect_right([k for k, _ in entries], key)

    @staticmethod
    def _child_at(page, entries, idx: int) -> int:
        return _extra(page) if idx == 0 else entries[idx - 1][1]

    def _find_leaf(self, key: bytes | None) -> int:
        page_id = self.root_page_id
        while True:
            with self._pin(page_id) as p:
                if p.page.page_type == PageType.BTREE_LEAF:
                    return page_id
                entries = _decode(p.page)
                idx = 0 if key is None else self._child_index(entries, key)
                page_id = self._child_at(p.page, entries, idx)

    # ---------------------------------------------------------------- reads

    def search(self, key: bytes) -> RID | None:
        leaf_id = self._find_leaf(key)
        with self._pin(leaf_id) as p:
            entries = _decode(p.page)
        i = bisect.bisect_left([k for k, _ in entries], key)
        if i < len(entries) and entries[i][0] == key:
            return entries[i][1]
        return None

    def range_scan(
        self, start_key: bytes | None = None, end_key: bytes | None = None
    ) -> Iterator[tuple[bytes, RID]]:
        """Inclusive on both ends; None means unbounded."""
        page_id = self._find_leaf(start_key)
        while page_id != INVALID_PAGE_ID:
            with self._pin(page_id) as p:
                entries = _decode(p.page)
                nxt = _extra(p.page)
            for key, rid in entries:
                if start_key is not None and key < start_key:
                    continue
                if end_key is not None and key > end_key:
                    return
                yield key, rid
            page_id = nxt

    def __iter__(self) -> Iterator[tuple[bytes, RID]]:
        return self.range_scan()

    # --------------------------------------------------------------- insert

    def insert(self, key: bytes, rid: RID) -> None:
        if not isinstance(key, (bytes, bytearray)):
            raise BTreeError("keys must be bytes")
        if len(key) > MAX_KEY_SIZE:
            raise BTreeError(f"key of {len(key)} bytes exceeds MAX_KEY_SIZE ({MAX_KEY_SIZE})")
        root_id = self.root_page_id
        split = self._insert(root_id, bytes(key), rid)
        if split is not None:
            self._grow_root(root_id, split)

    def _grow_root(self, old_root_id: int, split: tuple[bytes, int]) -> None:
        """The root itself split: a new root above both halves adds a level."""
        sep, right_id = split
        new_root = self._new_node(PageType.BTREE_INTERNAL, old_root_id)
        _encode(new_root, [(sep, right_id)])
        self.bpm.unpin_page(new_root.page_id, is_dirty=True)
        self._set_root(new_root.page_id)
        logger.debug("root split: new root %d", new_root.page_id)

    def _insert(self, page_id: int, key: bytes, rid: RID) -> tuple[bytes, int] | None:
        """Insert below page_id; return (separator, new_right_page_id) if it split."""
        with self._pin(page_id) as p:
            page = p.page
            entries = _decode(page)
            if page.page_type == PageType.BTREE_LEAF:
                i = bisect.bisect_left([k for k, _ in entries], key)
                if i < len(entries) and entries[i][0] == key:
                    raise DuplicateKeyError(f"key {key!r} already present")
                entries.insert(i, (key, rid))
                if _encode(page, entries):
                    p.dirty = True
                    return None
                return self._split_leaf(p, entries)

            idx = self._child_index(entries, key)
            child_id = self._child_at(page, entries, idx)
            child_split = self._insert(child_id, key, rid)
            if child_split is None:
                return None
            sep, right_id = child_split
            j = bisect.bisect_left([k for k, _ in entries], sep)
            entries.insert(j, (sep, right_id))
            if _encode(page, entries):
                p.dirty = True
                return None
            return self._split_internal(p, entries)

    def _split_leaf(self, p: _Pin, entries) -> tuple[bytes, int]:
        mid = min(_straddle_index(entries, LEAF_SLOT_SIZE) + 1, len(entries) - 1)
        right = self._new_node(PageType.BTREE_LEAF, _extra(p.page))
        _encode(right, entries[mid:])
        self.bpm.unpin_page(right.page_id, is_dirty=True)
        _encode(p.page, entries[:mid])
        _set_extra(p.page, right.page_id)
        p.dirty = True
        # A leaf split *copies* the median key up: the leaf keeps it, it is data (§17).
        return entries[mid][0], right.page_id

    def _split_internal(self, p: _Pin, entries) -> tuple[bytes, int]:
        mid = max(1, min(_straddle_index(entries, INTERNAL_SLOT_SIZE), len(entries) - 2))
        sep, right_leftmost = entries[mid]
        right = self._new_node(PageType.BTREE_INTERNAL, right_leftmost)
        _encode(right, entries[mid + 1:])
        self.bpm.unpin_page(right.page_id, is_dirty=True)
        _encode(p.page, entries[:mid])
        p.dirty = True
        # An internal split *pushes* the median up: it is only a router, so the
        # children must not keep it (§17).
        return sep, right.page_id

    def update(self, key: bytes, rid: RID) -> None:
        """Repoint an existing key at a new RID without touching tree shape."""
        leaf_id = self._find_leaf(key)
        with self._pin(leaf_id) as p:
            entries = _decode(p.page)
            i = bisect.bisect_left([k for k, _ in entries], key)
            if i >= len(entries) or entries[i][0] != key:
                raise BTreeError(f"key {key!r} not found")
            entries[i] = (key, rid)
            _encode(p.page, entries)
            p.dirty = True

    # --------------------------------------------------------------- delete

    def delete(self, key: bytes) -> None:
        root_id = self.root_page_id
        _underflows, split = self._delete(root_id, bytes(key))
        if split is not None:
            self._grow_root(root_id, split)
            return
        with self._pin(root_id) as p:
            if p.page.page_type == PageType.BTREE_LEAF or p.page.slot_count > 0:
                return
            new_root = _extra(p.page)          # root collapsed to its only child
            p.page.page_type = PageType.FREE
            p.dirty = True
        self._set_root(new_root)
        logger.debug("root collapsed to page %d", new_root)

    def _delete(self, page_id: int, key: bytes) -> tuple[bool, tuple[bytes, int] | None]:
        """Delete below page_id. Returns (underflows, split).

        A delete can split a node as well as shrink one: borrowing replaces a
        separator in the parent, and with variable-length keys the replacement can
        be longer than what it replaces. A parent that was nearly full then
        overflows, and has to split exactly as it would on an insert.
        """
        with self._pin(page_id) as p:
            page = p.page
            entries = _decode(page)
            if page.page_type == PageType.BTREE_LEAF:
                i = bisect.bisect_left([k for k, _ in entries], key)
                if i >= len(entries) or entries[i][0] != key:
                    raise BTreeError(f"key {key!r} not found")
                del entries[i]
                _encode(page, entries)
                p.dirty = True
                return _used(entries, LEAF_SLOT_SIZE) < MIN_USED, None

            idx = self._child_index(entries, key)
            child_underflows, child_split = self._delete(self._child_at(page, entries, idx), key)
            if child_split is not None:
                sep, right_id = child_split
                entries.insert(bisect.bisect_left([k for k, _ in entries], sep), (sep, right_id))
            elif child_underflows:
                self._rebalance(page, entries, idx)
            else:
                return False, None                 # nothing changed at this level
            p.dirty = True
            if _encode(page, entries):
                return _used(entries, INTERNAL_SLOT_SIZE) < MIN_USED, None
            return False, self._split_internal(p, entries)

    def _rebalance(self, parent_page, entries, idx: int) -> None:
        """Fix the underflowing child at `idx` by borrowing from or merging with a
        sibling. Edits the parent's `entries` in place; the caller re-encodes them."""
        child_id = self._child_at(parent_page, entries, idx)
        if idx < len(entries) and self._try_borrow(parent_page, entries, idx, child_id, right=True):
            return
        if idx > 0 and self._try_borrow(parent_page, entries, idx, child_id, right=False):
            return
        if idx < len(entries):
            self._merge(entries, child_id, entries[idx][1], sep_idx=idx)
        else:
            left_id = self._child_at(parent_page, entries, idx - 1)
            self._merge(entries, left_id, child_id, sep_idx=idx - 1)

    def _try_borrow(self, parent_page, entries, idx: int, child_id: int, right: bool) -> bool:
        """Move entries from a sibling into the underflowing child until it is back
        at MIN_USED.

        One entry is not always enough: the delete that caused the underflow may
        have removed a long key while the entries on offer are short. Returns False
        when the sibling runs out of entries it can spare. Whatever moved stays
        moved, and the caller merges instead — which still fits, because a sibling
        that cannot spare its next entry holds less than MIN_USED plus one entry.
        """
        sep_idx = idx if right else idx - 1
        sib_id = entries[idx][1] if right else self._child_at(parent_page, entries, idx - 1)
        with self._pin(child_id) as c, self._pin(sib_id) as s:
            is_leaf = c.page.page_type == PageType.BTREE_LEAF
            slot = LEAF_SLOT_SIZE if is_leaf else INTERNAL_SLOT_SIZE
            child_entries, sib_entries = _decode(c.page), _decode(s.page)
            child_extra, sib_extra = _extra(c.page), _extra(s.page)
            moved = False
            while _used(child_entries, slot) < MIN_USED and sib_entries:
                candidate = sib_entries[0] if right else sib_entries[-1]
                if _used(sib_entries, slot) - (slot + len(candidate[0])) < MIN_USED:
                    break
                if is_leaf:
                    if right:
                        child_entries.append(sib_entries.pop(0))
                        new_sep = sib_entries[0][0]
                    else:
                        child_entries.insert(0, sib_entries.pop())
                        new_sep = child_entries[0][0]
                else:
                    # The parent's separator comes down into the child, and the
                    # sibling's edge key goes up to take its place.
                    sep = entries[sep_idx][0]
                    if right:
                        child_entries.append((sep, sib_extra))
                        new_sep, sib_extra = sib_entries.pop(0)
                    else:
                        child_entries.insert(0, (sep, child_extra))
                        new_sep, child_extra = sib_entries.pop()
                entries[sep_idx] = (new_sep, entries[sep_idx][1])
                moved = True

            if moved:
                if not (_encode(c.page, child_entries) and _encode(s.page, sib_entries)):
                    raise BTreeError("borrow overflowed a page; MIN_USED is miscalibrated")
                if not is_leaf:
                    _set_extra(c.page, child_extra)
                    _set_extra(s.page, sib_extra)
                c.dirty = s.dirty = True
            return _used(child_entries, slot) >= MIN_USED

    def _merge(self, entries, left_id: int, right_id: int, sep_idx: int) -> None:
        """Fold the right node into the left one and drop the separator from the parent."""
        with self._pin(left_id) as l, self._pin(right_id) as r:
            is_leaf = l.page.page_type == PageType.BTREE_LEAF
            left_entries, right_entries = _decode(l.page), _decode(r.page)
            if is_leaf:
                merged = left_entries + right_entries
                _set_extra(l.page, _extra(r.page))  # keep the leaf chain intact
            else:
                # The separator is a router with no home in either child; pulling it
                # down is what gives the right node's leftmost child a key.
                merged = left_entries + [(entries[sep_idx][0], _extra(r.page))] + right_entries
            # Not an assert: under `python -O` the call inside it would vanish too.
            if not _encode(l.page, merged):
                raise BTreeError("merge overflowed a page; MIN_USED is miscalibrated")
            r.page.page_type = PageType.FREE  # ponytail: no free-page list; the page leaks
            l.dirty = r.dirty = True

        del entries[sep_idx]
        logger.debug("merged page %d into %d", right_id, left_id)
