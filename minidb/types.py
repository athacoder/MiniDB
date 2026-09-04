"""Canonical identifier aliases (spec §9.2)."""
PageId = int              # index into the page file; byte offset = page_id * PAGE_SIZE
RID = tuple[int, int]     # (page_id, slot_number) — a record's address
LSN = int                 # monotonically increasing; 0 means "no LSN yet"

INVALID_PAGE_ID: PageId = 0xFFFFFFFF
