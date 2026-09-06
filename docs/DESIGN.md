# Design decisions

Why things are the way they are, including the two places where a bug forced a change.

---

## 1. Positioned I/O without `pread`/`pwrite`

**Decision.** One `threading.Lock` around `lseek` + `read`/`write`, rather than
`os.pread` / `os.pwrite`.

**Why.** `pread`/`pwrite` are the right primitive — they carry the offset with the call,
so threads sharing a file descriptor cannot interleave a seek with someone else's read.
They do not exist on Windows. Holding a lock across the seek and the transfer gives the
same guarantee on every platform, at the cost of serialising I/O.

**Cost.** Page reads cannot proceed in parallel. Invisible while the engine is
single-threaded per operation; worth revisiting with real concurrency.

---

## 2. `fsync` is never implicit

**Decision.** `DiskManager.write_page` reaches the OS and stops there. Durability is
always an explicit `fsync()` call.

**Why.** `file.flush()` moves bytes from Python's buffer to the OS; it says nothing about
the platter. Conflating the two is the classic durability bug, so the API refuses to imply
it. The WAL decides when durability is actually required, and that is exactly at commit.

---

## 3. Checksums on every page

**Decision.** CRC32 over bytes 21..4096, stored at offset 17, verified on every read.
A mismatch raises `CorruptPageError` rather than returning the bytes.

**Why.** A 4 KB write can be interrupted mid-flight by a real crash, leaving a page
half-old and half-new. A silently corrupt page is worse than a loud crash: it would make
the recovery demo untrustworthy even if recovery itself were perfect.

The checksum covers only the bytes *after* itself — a self-referential checksum could never
verify.

**Not chosen.** A cryptographic hash. This defends against torn writes, not adversaries.

---

## 4. Variable-length keys in the B+Tree, with byte-based occupancy

**Decision.** Keys are arbitrary byte strings ordered lexicographically. A node splits when
its entries no longer fit a page, and underflows below `MIN_USED` **bytes** rather than
below a key count.

**Why.** One index type then serves the KV store (`b"user:1"`), integer primary keys, and
`TEXT` primary keys. Integers are encoded big-endian with the sign bit flipped, and floats
with the IEEE-754 sign trick, so byte order matches numeric order and the tree never needs
to know a column's type.

**The part that needed care.** With variable-length keys, "half full" has to be measured in
bytes, and the threshold cannot be picked arbitrarily. Let `C` be node capacity and `E` the
largest possible entry. A node underflows below `U`. The worst merge is an underflowing
node (`< U`) plus a sibling that could not spare an entry (`< U + E`) plus a separator
pulled down from the parent (`≤ E`):

```
U + (U + E) + E  ≤  C     ⟹     U ≤ (C - 2E) / 2
```

`MIN_USED = (CAPACITY - 2 * MAX_ENTRY) // 2` = 1769 bytes of 4071. Every merge fits by
construction rather than by hope — which is why `_merge` can assert rather than handle a
failure case. `MAX_KEY_SIZE` is 256 to keep that floor at a sensible ~43% fill.

Splits pick the point where the left side first exceeds half the *bytes*, not half the
entries, so a node full of wildly different key sizes still splits into two halves that
both fit.

**Also.** Leaf splits *copy* the median key up (the leaf keeps it; it is data). Internal
splits *push* it up and remove it from the children (it is only a router). Mixing these up
is the single most common B+Tree bug, so both paths say so in a comment.

---

## 5. Whole-node decode/encode on every mutation

**Decision.** A B+Tree node is decoded to a list of `(key, value)` tuples, mutated, and
re-encoded, rather than shifting slots and key bytes in place.

**Why.** In-place slot shifting is where byte-level off-by-ones live, and the B+Tree is the
hardest correctness surface in the project. Rebuilding the node is O(fanout) memcpy against
an operation already dominated by page I/O, and it makes deletion reclaim key bytes for
free — no compaction pass, no fragmentation.

**Cost.** ~4 KB of copying per node mutation. Measurable only if the page is already cached
and the workload is write-heavy.

---

## 6. Physical logging of the changed byte span

**Decision.** Log the literal before and after bytes of the range that changed on a page.
Not the SQL operation, not the whole page.

**Why physical, not logical.** Redo and undo become a memcpy. Neither needs to understand
what a heap record or a B+Tree node is, and neither can disagree with the code that
produced the change. Logical logging would need an inverse operation for every mutation and
would have to reason about whether that inverse is still valid.

**Why a span, not the whole page.** Whole-page images would be 8 KB per record. Diffing the
before and after images costs one comparison pass and shrinks a heap insert's record to
tens of bytes, with an identical record format.

**How it is captured.** The buffer pool snapshots a page when its pin count goes 0 → 1 and
diffs it on the unpin that drops it back to 0. This is why `heap_file.py` and
`bplus_tree.py` contain nothing about the WAL — the logging lives entirely at the pin
boundary they already go through.

---

## 7. LSN = byte offset in the log file

**Decision.** A record's LSN is where it starts in the file.

**Why.** "Is the record at LSN *X* durable?" becomes `X < flushed_upto`, with no lookup
table. Because records are only ever written in whole batches, `flushed_upto` always sits
on a record boundary, so the comparison is exact.

LSN 0 is reserved for "never logged", so the file opens with an 8-byte magic and the first
real record lands at offset 8.

---

## 8. Strict 2PL was a correctness requirement, not a feature

**This is the bug that changed the design.**

The crash demo failed with an index entry pointing at a heap slot that did not exist. The
cause:

1. An uncommitted transaction inserted a record into heap page 1. `slot_count` went 0 → 1.
2. Nine hundred committed transactions then inserted into that same page. `slot_count`
   reached 114.
3. The process was killed. Recovery undid the uncommitted transaction by writing its
   before-image back — restoring `slot_count` to 0 and orphaning every later record's slot.

**Physical undo is only sound if no other transaction modified the page in between.** The
spec's combination — physical logging *and* Strict 2PL — is coherent precisely because
page-level locks prevent that interleaving. Locking is not an isolation nicety layered on
top of recovery; it is what makes the recovery correct.

So the lock manager was brought forward, and the buffer pool now takes a page lock in
`fetch_page` before it takes its own mutex: exclusive when the thread is in a write
transaction, shared in a read transaction, none outside one.

**The visible consequence.** A long-lived uncommitted transaction genuinely blocks writers
to its pages. The crash demo opens its poison transaction *after* the committed stream ends
for exactly this reason — and that is honest behaviour, not a workaround.

**Deadlock.** A wait-for graph with cycle detection on each wait, plus a timeout as a
backstop. Timeout alone would have been simpler, but an unhandled deadlock in 2PL means a
test run that hangs forever with no error, which is miserable to debug.

**Cost.** Page-level granularity means two transactions touching different rows of the same
page still conflict. Record-level locking would fix that and would need the same care about
undo that page-level locking currently provides for free.

---

## 9. Frames track their own `page_id`

**The second bug that changed the design.** Page identity was read back out of the page
header at offset 0. A physical undo restores a page's bytes wholesale — including offset 0
— so a frame could report a `page_id` of 0 while the page table still keyed it by its real
id, and eviction would `KeyError`.

A page's identity is *where it lives*, not what its bytes claim. The frame now records it,
and the header field is only a sanity check. Relatedly, a newly allocated page's
before-image is now byte-identical to what `allocate_page` wrote (`blank_page_bytes`), so
the diff covers exactly what the caller changed — an earlier mismatch on `free_space_ptr`
would have left redo restoring only part of a fresh page.

---

## 10. Redo repeats history, including the losers

**Decision.** Redo replays *every* logged change from the earliest dirty-page `recLSN`,
including changes by transactions that undo is about to reverse.

**Why.** It is tempting to redo only committed transactions and skip the rest. That is
wrong: undo works by walking backwards from the state at crash time, so that state has to
be reconstructed first. Redo restores history; undo then edits it.

The idempotency check is the page's own LSN: a record is skipped only when
`page_lsn >= record.lsn`, meaning the change is already durably applied.

**CLRs.** Every undo action writes a compensation record pointing past what it just
reversed. CLRs are never themselves undone, which is what makes a crash *during* recovery
recoverable — tested directly.

---

## 11. The catalog bootstraps from a hardcoded page

**Decision.** Page 0 is the file header, at a fixed location, holding the root page ids of
everything else.

**Why.** The engine has to find its own metadata before it knows anything, and looking that
up in the thing being bootstrapped is an infinite regress. One hardcoded page number ends
it. A `kind` byte distinguishes a KV file from a SQL file, so opening the wrong one gives a
clear error instead of a confusing failure later.

---

## 12. NULLs are a bitmap, not a sentinel

**Decision.** A per-record bitmap; a NULL column occupies no bytes at all.

**Why.** Any sentinel value is a value some column legitimately wants to store. The bitmap
also makes NULL free rather than expensive, and it is what Postgres and SQLite both do.

Comparisons follow SQL's three-valued logic: `NULL = NULL` is unknown, and `WHERE` keeps a
row only when the predicate is definitely true. `ORDER BY` sorts NULLs last ascending, which
keeps `None` out of Python's comparison operators entirely.

---

## 13. Column resolution happens at plan time

**Decision.** `FilterOp`, `ProjectOp`, `NestedLoopJoinOp` and `UpdateOp` resolve every
column reference in their constructors.

**Why.** Originally resolution happened per row, inside `evaluate`. That meant an ambiguous
or unknown column raised against a populated table and *silently succeeded against an empty
one*, because no row ever reached the expression. An error that depends on how much data
you have is not an error you can rely on.

---

## 14. Index bounds are inclusive; the filter makes them exact

**Decision.** The planner maps `>` and `>=` to the same inclusive lower bound, and `<` and
`<=` to the same inclusive upper bound. The full `WHERE` clause still runs as a filter above
the scan.

**Why.** The index narrows the scan; the filter makes it correct. Keeping strictness out of
the index means one code path in the B+Tree instead of four, and the filter has to be there
anyway for the conjuncts that could not be pushed down. A test asserts index and sequential
scans return identical rows for every comparison operator.

`OR` is never pushed into an index range, which is why `conjuncts()` splits only on `AND`.

---

## 15. Results are materialised

**Decision.** `Database.execute` collects every row before returning.

**Why.** A streamed result set would outlive the transaction that produced it, and the
locks it depends on. Materialising keeps the transaction boundary honest.

**Cost.** A large result set is held in memory. The fix is an explicit cursor object that
owns its transaction — worth doing when result sizes justify it.

---

## Deliberate limitations

| Limitation | Why it is acceptable now | What lifting it needs |
|---|---|---|
| One index per table (the primary key) | Rule-based planning has one decision to make | Secondary index metadata in the catalog; index maintenance on every write |
| Page-level locks | Makes physical undo sound; correct if coarse | Record-level locks *plus* logical undo for page-reorganising operations |
| Nested-loop join only | Correct for any input size | Hash join for equijoins; row-count estimates to choose |
| No free-page list | Merges and `DROP` are rare in tested workloads | A free-list page chain, or a bitmap page per extent |
| No checkpointing | Recovery scans the whole log | `CHECKPOINT` records already exist in the log format; Analysis already merges them |
| Log held in memory during recovery | Logs are small at this scale | Positioned reads keyed by LSN instead of a dict |
| Append-only heap page selection | Space from deletes is not reused | A free-space map per heap file |

Every one of these is marked in the code with a `ponytail:` comment naming the ceiling and
the upgrade path, so the limitation is visible where it bites rather than only here.
