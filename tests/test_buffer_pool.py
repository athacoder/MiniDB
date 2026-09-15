import pytest

from minidb.config import PAGE_SIZE
from minidb.errors import BufferPoolFullError, PageNotFoundError
from minidb.storage.buffer_pool import BufferPoolManager
from minidb.storage.disk_manager import DiskManager
from minidb.storage.page import Page


@pytest.fixture
def pool(tmp_path):
    dm = DiskManager(str(tmp_path / "bp.db"))
    bpm = BufferPoolManager(dm, num_frames=10)
    yield bpm
    dm.close()


def test_hundred_pages_through_ten_frames_evicts_and_persists(pool):
    """Acceptance: 100 distinct pages through 10 frames; dirty pages written back, not dropped."""
    for i in range(100):
        page = pool.new_page()
        assert page.page_id == i
        page.data[100:104] = i.to_bytes(4, "little")
        pool.unpin_page(i, is_dirty=True)

    assert pool.disk.num_pages == 100
    for i in range(100):
        page = pool.fetch_page(i)
        assert int.from_bytes(page.data[100:104], "little") == i, "dirty page was dropped"
        pool.unpin_page(i, is_dirty=False)


def test_eviction_follows_lru_order(pool):
    for i in range(10):
        pool.new_page()
        pool.unpin_page(i, is_dirty=False)
    # Touch page 0 so it is the most recently used; page 1 becomes the LRU victim.
    pool.fetch_page(0)
    pool.unpin_page(0, is_dirty=False)

    pool.new_page()  # forces exactly one eviction
    assert pool.is_cached(0), "most-recently-used page was evicted"
    assert not pool.is_cached(1), "LRU victim was not page 1"


def test_pinned_pages_are_never_evicted(pool):
    for i in range(10):
        pool.new_page()  # all ten stay pinned
    with pytest.raises(BufferPoolFullError):
        pool.new_page()
    for i in range(10):
        assert pool.is_cached(i)


def test_pin_count_supports_multiple_concurrent_callers(pool):
    pool.new_page()
    pool.fetch_page(0)
    assert pool.pin_count(0) == 2
    pool.unpin_page(0, is_dirty=False)
    assert pool.pin_count(0) == 1
    assert not pool.is_cached(1)  # still unevictable while one pinner remains
    pool.unpin_page(0, is_dirty=False)
    assert pool.pin_count(0) == 0


def test_dirty_flag_is_sticky_across_unpins(pool):
    pool.new_page()
    pool.fetch_page(0)
    pool.unpin_page(0, is_dirty=True)
    pool.unpin_page(0, is_dirty=False)  # must not clear the earlier dirty mark
    page = pool.fetch_page(0)
    page.data[50] = 0x99
    pool.unpin_page(0, is_dirty=True)
    pool.flush_all()
    assert Page(data=pool.disk.read_page(0)).data[50] == 0x99


def test_over_unpin_raises(pool):
    pool.new_page()
    pool.unpin_page(0, is_dirty=False)
    with pytest.raises(PageNotFoundError):
        pool.unpin_page(0, is_dirty=False)


def test_wal_hook_is_called_before_a_dirty_page_reaches_disk(pool):
    """Phase 6's integration point: the log must be flushed past the page's LSN first."""
    flushed = []

    class FakeLog:
        def flush(self, upto_lsn):
            flushed.append(upto_lsn)

    pool.log_manager = FakeLog()
    page = pool.new_page()
    page.page_lsn = 42
    pool.unpin_page(0, is_dirty=True)
    pool.flush_all()
    assert flushed == [42], "dirty page flushed without flushing its log record first"


def test_a_failed_fetch_does_not_leak_a_frame(pool):
    for _ in range(pool.num_frames + 1):
        with pytest.raises(PageNotFoundError):
            pool.fetch_page(10_000)
    for _ in range(pool.num_frames):   # every frame is still there to be used
        pool.new_page()
