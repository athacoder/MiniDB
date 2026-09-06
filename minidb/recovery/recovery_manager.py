"""Phase 7 — ARIES-lite crash recovery: Analysis, Redo, Undo.

Analysis rebuilds who was running and which pages were dirty at crash time.
Redo *repeats history exactly* — every logged change is replayed, including
those of transactions that are about to be undone, because the undo pass is
what sorts winners from losers, not the redo pass (§17).
Undo walks each loser's prevLSN chain backwards, writing a CLR for every action
it reverses so that a second crash mid-recovery is itself recoverable.
"""
import heapq
import logging

from ..wal.log_record import LogRecord, LogRecordType

logger = logging.getLogger("minidb.recovery")


class RecoveryManager:
    def __init__(self, bpm, log_manager):
        self.bpm = bpm
        self.log = log_manager

    # ------------------------------------------------------------ primitives

    def _apply(self, page_id: int, offset: int, image: bytes, new_lsn: int) -> None:
        """Write an image straight onto a page and stamp its pageLSN."""
        self._ensure_page_exists(page_id)
        page = self.bpm.fetch_page(page_id)
        page.data[offset:offset + len(image)] = image
        page.page_lsn = new_lsn
        self.bpm.unpin_page(page_id, is_dirty=True)

    def _ensure_page_exists(self, page_id: int) -> None:
        """A crash can lose the file extension that an allocation had already
        logged, leaving the log referring to pages past the end of the file."""
        while self.bpm.disk.num_pages <= page_id:
            self.bpm.disk.allocate_page()

    def _page_lsn(self, page_id: int) -> int:
        self._ensure_page_exists(page_id)
        page = self.bpm.fetch_page(page_id)
        try:
            return page.page_lsn
        finally:
            self.bpm.unpin_page(page_id, is_dirty=False)

    # -------------------------------------------------------------- recovery

    def recover(self) -> dict:
        """Run all three passes. Returns a small summary, handy for the demo."""
        prior_txn, self.bpm.current_txn = self.bpm.current_txn, None
        try:
            records, att, dpt = self._analysis()
            redone = self._redo(records, dpt)
            undone = self._undo(records, att)
            self.bpm.flush_all()
            self.bpm.disk.fsync()
            self.log.flush()
        finally:
            self.bpm.current_txn = prior_txn
        summary = {"losers": sorted(att), "redone": redone, "undone": undone}
        logger.debug("recovery complete: %s", summary)
        return summary

    def _analysis(self) -> tuple[dict[int, LogRecord], dict[int, int], dict[int, int]]:
        """Rebuild the active-transaction table and the dirty-page table."""
        # ponytail: the whole log is held in memory, keyed by LSN, so undo can seek
        # backwards. Swap for positioned reads once logs outgrow RAM.
        records: dict[int, LogRecord] = {}
        att: dict[int, int] = {}   # txn_id -> last_lsn seen
        dpt: dict[int, int] = {}   # page_id -> recLSN, the first record that dirtied it

        for rec in self.log.read_records():
            records[rec.lsn] = rec
            if rec.type is LogRecordType.CHECKPOINT:
                att.update(rec.active_txns)
                for page_id, rec_lsn in rec.dirty_pages.items():
                    dpt.setdefault(page_id, rec_lsn)
                continue
            if rec.type in (LogRecordType.COMMIT, LogRecordType.END):
                att.pop(rec.txn_id, None)   # finished; nothing left to undo
                continue
            att[rec.txn_id] = rec.lsn
            if rec.type in (LogRecordType.UPDATE, LogRecordType.CLR):
                dpt.setdefault(rec.page_id, rec.lsn)

        logger.debug("analysis: losers=%s dirty_pages=%d", sorted(att), len(dpt))
        return records, att, dpt

    def _redo(self, records: dict[int, LogRecord], dpt: dict[int, int]) -> int:
        if not dpt:
            return 0
        start = min(dpt.values())
        applied = 0
        for lsn in sorted(records):
            if lsn < start:
                continue
            rec = records[lsn]
            if rec.type not in (LogRecordType.UPDATE, LogRecordType.CLR):
                continue
            if rec.page_id not in dpt or lsn < dpt[rec.page_id]:
                continue
            # Idempotency: a page whose LSN already covers this record has the
            # change durably applied, so replaying it would be wasted work.
            if self._page_lsn(rec.page_id) >= lsn:
                continue
            image = rec.after if rec.type is LogRecordType.UPDATE else rec.before
            self._apply(rec.page_id, rec.offset, image, lsn)
            applied += 1
            logger.debug("redo %s lsn=%d page=%d", rec.type.name, lsn, rec.page_id)
        logger.debug("redo applied %d records", applied)
        return applied

    def _undo(self, records: dict[int, LogRecord], att: dict[int, int]) -> int:
        """Undo every loser, newest action first across all of them at once."""
        pending = [(-lsn, txn_id) for txn_id, lsn in att.items() if lsn]
        heapq.heapify(pending)
        last_lsn = dict(att)
        undone = 0

        while pending:
            neg_lsn, txn_id = heapq.heappop(pending)
            rec = records.get(-neg_lsn)
            if rec is None:
                continue
            if rec.type is LogRecordType.UPDATE:
                clr = LogRecord(
                    type=LogRecordType.CLR,
                    txn_id=txn_id,
                    prev_lsn=last_lsn[txn_id],
                    page_id=rec.page_id,
                    offset=rec.offset,
                    before=rec.before,           # the image being restored
                    undo_next_lsn=rec.prev_lsn,
                )
                clr_lsn = self.log.append(clr)
                records[clr_lsn] = clr
                last_lsn[txn_id] = clr_lsn
                self._apply(rec.page_id, rec.offset, rec.before, clr_lsn)
                undone += 1
                nxt = rec.prev_lsn
                logger.debug("undo lsn=%d page=%d via clr %d", rec.lsn, rec.page_id, clr_lsn)
            elif rec.type is LogRecordType.CLR:
                # CLRs are never undone; jump past what this one already reversed.
                nxt = rec.undo_next_lsn
            else:
                nxt = rec.prev_lsn

            if nxt:
                heapq.heappush(pending, (-nxt, txn_id))
            else:
                end = LogRecord(
                    type=LogRecordType.END, txn_id=txn_id, prev_lsn=last_lsn[txn_id]
                )
                last_lsn[txn_id] = self.log.append(end)
        return undone

    # ------------------------------------------------------- online rollback

    def rollback(self, txn) -> None:
        """Undo one live transaction — the same walk as the undo pass, one txn wide."""
        prior_txn, self.bpm.current_txn = self.bpm.current_txn, None
        try:
            by_lsn = {rec.lsn: rec for rec in self.log.read_records()}
            lsn = txn.last_lsn
            while lsn:
                rec = by_lsn.get(lsn)
                if rec is None:
                    break
                if rec.type is LogRecordType.UPDATE:
                    clr = LogRecord(
                        type=LogRecordType.CLR,
                        txn_id=txn.txn_id,
                        prev_lsn=txn.last_lsn,
                        page_id=rec.page_id,
                        offset=rec.offset,
                        before=rec.before,
                        undo_next_lsn=rec.prev_lsn,
                    )
                    clr_lsn = self.log.append(clr)
                    by_lsn[clr_lsn] = clr
                    txn.last_lsn = clr_lsn
                    self._apply(rec.page_id, rec.offset, rec.before, clr_lsn)
                    lsn = rec.prev_lsn
                elif rec.type is LogRecordType.CLR:
                    lsn = rec.undo_next_lsn
                else:
                    lsn = rec.prev_lsn
        finally:
            self.bpm.current_txn = prior_txn
