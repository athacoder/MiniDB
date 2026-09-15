# Architecture

How the layers fit together, and the exact bytes each one writes.

## Layering

Each layer talks only to the one below it. That is what makes the storage engine usable
without the SQL layer, and what let the WAL be added in Phase 6 without touching the heap
file or the B+Tree at all.

```
minidb/
├── engine.py               Engine, MiniDBKV, Database — the wiring
├── cli.py                  REPL
├── config.py               PAGE_SIZE and friends, defined once
├── errors.py               exception hierarchy
├── types.py                PageId, RID, LSN
├── storage/
│   ├── disk_manager.py     file  ↔  fixed-size pages, checksums
│   ├── buffer_pool.py      page cache, pinning, LRU, WAL hook, lock hook
│   ├── page.py             the shared page header
│   └── heap_file.py        slotted pages, variable-length records
├── index/
│   └── bplus_tree.py       ordered byte keys → RIDs
├── wal/
│   ├── log_record.py       record types and their binary format
│   └── log_manager.py      append, flush, LSN assignment
├── recovery/
│   └── recovery_manager.py Analysis / Redo / Undo, and online rollback
├── txn/
│   ├── transaction.py      lifecycle: begin, commit, abort
│   └── lock_manager.py     Strict 2PL table, wait-for-graph deadlock detection
├── catalog/
│   └── catalog.py          schemas, record format, table handles
└── sql/
    ├── lexer.py            text → tokens
    ├── ast.py              dataclass nodes
    ├── parser.py           recursive descent
    ├── planner.py          AST → physical plan
    └── executor.py         Volcano operators
```

## On-disk format

### Page header — 21 bytes, every page type

Heap pages, B+Tree nodes, the catalog and the file header all start with this.

| Offset | Size | Field | Format | Meaning |
|---:|---:|---|---|---|
| 0 | 4 | `page_id` | `<I` | Self-identifying, for sanity checks |
| 4 | 8 | `page_lsn` | `<Q` | LSN of the last log record that modified this page; 0 = never logged |
| 12 | 1 | `page_type` | `<B` | 0 free, 1 heap, 2 btree internal, 3 btree leaf, 4 catalog |
| 13 | 2 | `slot_count` | `<H` | Slots (heap) or entries (B+Tree) in use |
| 15 | 2 | `free_space_ptr` | `<H` | Where free space begins |
| 17 | 4 | `checksum` | `<I` | CRC32 over bytes 21..4096 |
| 21 | 4075 | payload | — | Type-specific |

The checksum covers only the bytes *after* itself. A checksum that included its own field
could never verify.

### Heap page

```
[0]   21-byte header
[21]  next_page_id (uint32)          chain to the next heap page
[25]  slot directory, growing  ->    (offset uint16, length int16) per slot
      ... free space ...
      <-  record bytes, growing back from the end of the page
```

The slot array grows forward and record bytes grow backward; free space is what is left
between them. `length == -1` is a tombstone: the record is gone but the slot number is
never reused, so a RID handed out stays valid forever — which matters because that is
exactly what the B+Tree stores.

### B+Tree node

```
[0]   21-byte header
[21]  uint32     leaf: next_leaf_page_id | internal: leftmost_child | meta: root_page_id
[25]  slot directory, growing  ->
      ... free space ...
      <-  key bytes, growing back from the end of the page
```

Leaf slot: `<HHIH` — key offset, key length, RID page, RID slot.
Internal slot: `<HHI` — key offset, key length, child page id.

An internal node with *n* entries has *n+1* children: the leftmost child covers keys below
the first separator, and entry *i*'s child covers keys at or above separator *i*.

A tree's identity is its **meta page**, not its root. The root page id lives in that meta
page, so a root split or collapse cannot leave a caller holding a stale root id.

### Record format

```
[null bitmap, ceil(ncols/8) bytes][fixed-length values][variable-length values]
```

Fixed-length values (`INTEGER` `<q`, `FLOAT` `<d`, `BOOLEAN` `<B`) come first in schema
order, then the variable-length ones (`TEXT`, each prefixed with a `<I` length), also in
schema order. A NULL column contributes only its bit and occupies no bytes.

This is what keeps `HeapFile` schema-agnostic: it stores and returns opaque bytes, and only
`catalog.py` knows how to read them against a schema.

### Log record

```
uint32 length        total bytes, so a forward scan can step record to record
uint32 crc           CRC32 of every byte after this field
uint8  type          BEGIN COMMIT ABORT UPDATE CLR CHECKPOINT END
uint32 txn_id
uint64 prev_lsn      previous record of this transaction; 0 ends the chain
...    payload
```

`UPDATE` carries `page_id`, `offset`, and the before and after images of the changed byte
span. `CLR` carries the image to restore plus `undo_next_lsn`.

The file starts with a 16-byte header: the magic `MDBWAL02` and a `uint64` base LSN. A
record's **LSN is the base plus its byte offset in the file**, which turns "is this record
durable?" into a comparison rather than a lookup. The base is 0 for a new log and moves
only when a clean shutdown truncates the log, so LSNs never go backwards.

### File header — page 0

```
[21] magic  "MDB1"
[25] kind   1 = key-value store, 2 = SQL database
[26] slots  uint32 each — KV: heap root, index meta.  SQL: catalog heap root.
```

The engine has to find its own metadata before it knows anything else, so page 0's
location is hardcoded rather than looked up. Everything else is reachable from here.

## Request paths

### `SELECT name FROM users WHERE id = 2`

1. `lexer` → tokens; `parser` → `SelectStmt`.
2. `planner` splits `WHERE` on top-level `AND`, sees `id = 2` against the key column, and
   builds `ProjectOp(FilterOp(IndexScanOp(users, id=2)))`.
3. `executor` pulls one row at a time. `IndexScanOp` asks the B+Tree for the RID, the heap
   file for the bytes, and `decode_row` for the values.
4. Every page fetch goes through the buffer pool, which takes a shared page lock — as the
   caller's transaction, or as a short-lived reader released when the statement ends.

### `INSERT INTO users VALUES (3, 'alan')`

1. Parse, plan to `InsertOp`.
2. `Database.execute` opens a transaction, so the buffer pool now snapshots each page it
   pins and takes exclusive page locks.
3. The heap file writes the record; the B+Tree inserts `key → RID`.
4. The unpin that ends this thread's hold on a page diffs it against the snapshot and
   appends one `UPDATE` record covering the changed span. The record is also kept on the
   transaction, so an abort can undo it without rereading the log.
5. Commit appends a `COMMIT` record and `fsync`s the log up through it. Only then does the
   call return.
6. The dirty pages may still be in memory — that is fine. Redo will replay them.

### Opening a file after a crash

1. Cut the log at its last record whose CRC still matches, and drop any partial page at the
   end of the data file. If a record remains, run recovery before anything else.
2. **Analysis** scans the log forward, rebuilding which transactions were live and which
   pages were dirty.
3. **Redo** replays every logged change from the earliest dirty-page `recLSN`, *including
   changes by transactions that are about to be undone*. A record is skipped only when the
   page's own `page_lsn` already covers it.
4. **Undo** walks each loser's `prev_lsn` chain backwards, writing a CLR for every action it
   reverses. CLRs are never undone; they point past what they already reversed.
5. Flush, `fsync`, then read the header and attach to the catalog. A header page still blank
   means the crash interrupted the file's creation, so it is created again.

A clean `close()` flushes every page, `fsync`s the data file, and truncates the log; the next
open then has nothing to recover.

## The two hooks in the buffer pool

Everything above the buffer pool is oblivious to logging and locking, because both were
added as hooks inside it rather than as parameters threaded through every caller:

- **Logging.** When a thread in a write transaction first pins a page, the pool snapshots
  it; that thread's last unpin diffs against the snapshot. One `UPDATE` record per
  modification, and neither `heap_file.py` nor `bplus_tree.py` contains a single line about
  the WAL. The window belongs to the thread rather than the frame, so another thread holding
  the same page cannot close it, and changing a page from a read scope raises instead of
  going unlogged.
- **Locking.** `fetch_page` takes a page lock before it takes the pool's own mutex, in the
  mode the current thread's transaction is running in — exclusive for writes, shared for
  reads. A read with no transaction of its own runs as a short-lived reader, so it is
  locked too.
