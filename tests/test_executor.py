"""Phases 9-12 acceptance: catalog, planner and executor working over the real
storage engine — SQL in, correct rows out, still correct after a reopen."""
import pytest

from minidb import Database
from minidb.catalog.catalog import (
    Column,
    DataType,
    TableSchema,
    decode_row,
    encode_key,
    encode_row,
)
from minidb.errors import ExecutionError, PlanError, TransactionAbortedError


@pytest.fixture
def db(tmp_path):
    with Database(str(tmp_path / "sql.db"), frames=64) as database:
        database.execute(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, ok BOOLEAN)"
        )
        database.execute(
            "INSERT INTO users VALUES "
            "(1, 'ada', 36, TRUE), (2, 'grace', 45, FALSE), "
            "(3, 'alan', 41, TRUE), (4, 'edsger', NULL, NULL)"
        )
        yield database


# ------------------------------------------------------------ record format

def test_row_round_trips_through_the_null_bitmap_format():
    schema = TableSchema("t", [
        Column("a", DataType.INTEGER),
        Column("b", DataType.TEXT),
        Column("c", DataType.FLOAT),
        Column("d", DataType.BOOLEAN),
        Column("e", DataType.TEXT),
    ])
    for values in (
        [1, "hello", 2.5, True, "world"],
        [None, None, None, None, None],
        [7, None, 0.0, False, "only-e"],
        [-5, "", 1e300, True, None],
    ):
        assert decode_row(schema, encode_row(schema, values)) == values


def test_null_columns_cost_only_their_bit():
    schema = TableSchema("t", [Column("a", DataType.TEXT), Column("b", DataType.TEXT)])
    assert len(encode_row(schema, [None, None])) < len(encode_row(schema, ["xx", "yy"]))


def test_not_null_is_enforced():
    schema = TableSchema("t", [Column("a", DataType.INTEGER, nullable=False)])
    with pytest.raises(ExecutionError, match="NOT NULL"):
        encode_row(schema, [None])


@pytest.mark.parametrize(
    "dtype, values",
    [
        (DataType.INTEGER, [-(2**40), -1, 0, 1, 2**40]),
        (DataType.FLOAT, [-1e300, -2.5, -0.0, 0.0, 2.5, 1e300]),
        (DataType.TEXT, ["", "a", "ab", "b", "z"]),
        (DataType.BOOLEAN, [False, True]),
    ],
)
def test_index_keys_sort_the_way_their_values_do(dtype, values):
    encoded = [encode_key(dtype, v) for v in values]
    assert encoded == sorted(encoded), f"{dtype.name} key order does not match value order"


def test_wrong_type_is_rejected():
    schema = TableSchema("t", [Column("a", DataType.INTEGER)])
    with pytest.raises(ExecutionError, match="cannot store"):
        encode_row(schema, ["not a number"])


# ------------------------------------------------------------------ queries

def test_select_star_returns_every_column(db):
    result = db.execute("SELECT * FROM users")
    assert result.columns == ["id", "name", "age", "ok"]
    assert sorted(r[0] for r in result.rows) == [1, 2, 3, 4]


def test_projection_and_aliases(db):
    result = db.execute("SELECT name AS who, age FROM users WHERE id = 1")
    assert result.columns == ["who", "age"]
    assert result.rows == [["ada", 36]]


def test_where_with_and_or_and_parentheses(db):
    rows = db.execute(
        "SELECT name FROM users WHERE (age > 40 AND ok = TRUE) OR name = 'ada'"
    ).rows
    assert sorted(r[0] for r in rows) == ["ada", "alan"]


def test_null_comparisons_are_unknown_not_true(db):
    """SQL three-valued logic: NULL = NULL is unknown, so WHERE drops the row."""
    assert db.execute("SELECT name FROM users WHERE age = NULL").rows == []
    assert db.execute("SELECT name FROM users WHERE age <> 100").rowcount == 3
    assert db.execute("SELECT name FROM users WHERE age IS NULL").rows == [["edsger"]]
    assert db.execute("SELECT name FROM users WHERE age IS NOT NULL").rowcount == 3


def test_order_by_puts_nulls_last_and_respects_direction(db):
    ascending = [r[0] for r in db.execute("SELECT age FROM users ORDER BY age").rows]
    assert ascending == [36, 41, 45, None]
    descending = [r[0] for r in db.execute("SELECT age FROM users ORDER BY age DESC").rows]
    assert descending[0] is None and descending[1:] == [45, 41, 36]


def test_order_by_a_column_that_is_not_selected(db):
    assert [r[0] for r in db.execute("SELECT name FROM users ORDER BY id DESC").rows] == [
        "edsger", "alan", "grace", "ada"
    ]


def test_limit(db):
    assert db.execute("SELECT * FROM users ORDER BY id LIMIT 2").rowcount == 2
    assert db.execute("SELECT * FROM users LIMIT 0").rowcount == 0
    assert db.execute("SELECT * FROM users ORDER BY id LIMIT 99").rowcount == 4


def test_join(db):
    db.execute("CREATE TABLE orders (oid INTEGER PRIMARY KEY, uid INTEGER, total FLOAT)")
    db.execute("INSERT INTO orders VALUES (10, 1, 9.5), (11, 1, 4.5), (12, 3, 20.0)")
    rows = db.execute(
        "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.uid "
        "WHERE o.total > 5 ORDER BY o.total"
    ).rows
    assert rows == [["ada", 9.5], ["alan", 20.0]]


def test_ambiguous_column_in_a_join_is_rejected(db):
    db.execute("CREATE TABLE other (id INTEGER PRIMARY KEY, name TEXT)")
    with pytest.raises(PlanError, match="ambiguous"):
        db.execute("SELECT name FROM users JOIN other ON users.id = other.id")


# ---------------------------------------------------------------------- DML

def test_insert_with_an_explicit_column_list(db):
    db.execute("INSERT INTO users (name, id) VALUES ('linus', 5)")
    assert db.execute("SELECT id, name, age FROM users WHERE id = 5").rows == [[5, "linus", None]]


def test_duplicate_primary_key_is_rejected(db):
    with pytest.raises(ExecutionError, match="duplicate"):
        db.execute("INSERT INTO users VALUES (1, 'clash', 1, TRUE)")
    assert db.execute("SELECT * FROM users").rowcount == 4


def test_update_touches_only_matching_rows(db):
    assert db.execute("UPDATE users SET age = 37 WHERE name = 'ada'").rows == [[1]]
    assert db.execute("SELECT age FROM users WHERE id = 1").rows == [[37]]
    assert db.execute("SELECT age FROM users WHERE id = 2").rows == [[45]]


def test_update_can_move_a_primary_key(db):
    db.execute("UPDATE users SET id = 99 WHERE id = 2")
    assert db.execute("SELECT name FROM users WHERE id = 99").rows == [["grace"]]
    assert db.execute("SELECT name FROM users WHERE id = 2").rows == []


def test_update_without_where_hits_everything(db):
    assert db.execute("UPDATE users SET ok = FALSE").rows == [[4]]
    assert db.execute("SELECT * FROM users WHERE ok = TRUE").rowcount == 0


def test_delete_with_and_without_a_where(db):
    assert db.execute("DELETE FROM users WHERE id = 3").rows == [[1]]
    assert db.execute("SELECT * FROM users").rowcount == 3
    assert db.execute("DELETE FROM users").rows == [[3]]
    assert db.execute("SELECT * FROM users").rowcount == 0


def test_deleted_keys_can_be_reinserted(db):
    db.execute("DELETE FROM users WHERE id = 1")
    db.execute("INSERT INTO users VALUES (1, 'reused', 1, TRUE)")
    assert db.execute("SELECT name FROM users WHERE id = 1").rows == [["reused"]]


# ------------------------------------------------------------------ planner

def test_planner_uses_the_index_for_a_key_equality(db):
    assert "IndexScanOp" in db.explain("SELECT * FROM users WHERE id = 2")
    assert "SeqScanOp" not in db.explain("SELECT * FROM users WHERE id = 2")


def test_planner_uses_the_index_for_a_key_range(db):
    plan = db.explain("SELECT * FROM users WHERE id >= 2 AND id <= 3")
    assert "IndexScanOp" in plan and "between 2 and 3" in plan


def test_planner_falls_back_to_a_sequential_scan(db):
    assert "SeqScanOp" in db.explain("SELECT * FROM users WHERE name = 'ada'")
    assert "SeqScanOp" in db.explain("SELECT * FROM users")
    # OR cannot be pushed into an index range.
    assert "SeqScanOp" in db.explain("SELECT * FROM users WHERE id = 1 OR name = 'x'")


@pytest.mark.parametrize(
    "predicate, keep",
    [
        ("id > 2", lambda i: i > 2),
        ("id >= 2", lambda i: i >= 2),
        ("id < 3", lambda i: i < 3),
        ("id <= 3", lambda i: i <= 3),
        ("id = 2", lambda i: i == 2),
        ("id <> 2", lambda i: i != 2),
        ("id >= 2 AND id < 4", lambda i: 2 <= i < 4),
        ("id > 1 AND id <= 3", lambda i: 1 < i <= 3),
    ],
)
def test_index_and_sequential_scans_agree(db, predicate, keep):
    """A narrowed scan must be exact, not merely close: index bounds are
    inclusive, so the filter above the scan is what makes < and > strict."""
    rows = db.execute(f"SELECT id FROM users WHERE {predicate} ORDER BY id").rows
    assert [r[0] for r in rows] == [i for i in (1, 2, 3, 4) if keep(i)], \
        f"WHERE {predicate} returned the wrong rows"


# ------------------------------------------------------------------ catalog

def test_tables_and_schemas_survive_a_reopen(tmp_path):
    path = str(tmp_path / "persist.db")
    with Database(path) as db:
        db.execute("CREATE TABLE a (id INTEGER PRIMARY KEY, v TEXT NOT NULL)")
        db.execute("CREATE TABLE b (k TEXT PRIMARY KEY, n FLOAT)")
        db.execute("INSERT INTO a VALUES (1, 'x'), (2, 'y')")
        db.execute("INSERT INTO b VALUES ('key', 1.5)")

    with Database(path) as db:
        assert db.tables == ["a", "b"]
        assert db.execute("SELECT v FROM a ORDER BY id").rows == [["x"], ["y"]]
        assert db.execute("SELECT n FROM b WHERE k = 'key'").rows == [[1.5]]
        schema = db.catalog.get("a").schema
        assert [c.name for c in schema.columns] == ["id", "v"]
        assert not schema.columns[1].nullable


def test_text_primary_key_indexes_correctly(tmp_path):
    with Database(str(tmp_path / "text.db")) as db:
        db.execute("CREATE TABLE t (k TEXT PRIMARY KEY, v INTEGER)")
        for word in ("pear", "apple", "fig", "cherry"):
            db.execute(f"INSERT INTO t VALUES ('{word}', {len(word)})")
        assert [r[0] for r in db.execute("SELECT k FROM t WHERE k >= 'c' AND k <= 'p'").rows] \
            == ["cherry", "fig"]
        assert db.execute("SELECT v FROM t WHERE k = 'apple'").rows == [[5]]


def test_declared_primary_key_need_not_be_the_first_column(tmp_path):
    with Database(str(tmp_path / "pk.db")) as db:
        db.execute("CREATE TABLE t (label TEXT, id INTEGER PRIMARY KEY)")
        db.execute("INSERT INTO t VALUES ('one', 1), ('two', 2)")
        assert "IndexScanOp" in db.explain("SELECT * FROM t WHERE id = 2")
        assert db.execute("SELECT label FROM t WHERE id = 2").rows == [["two"]]


def test_drop_table(db):
    db.execute("DROP TABLE users")
    assert db.tables == []
    with pytest.raises(PlanError, match="no such table"):
        db.execute("SELECT * FROM users")


@pytest.mark.parametrize(
    "sql, message",
    [
        ("SELECT * FROM nope", "no such table"),
        ("SELECT nope FROM users", "no such column"),
        ("CREATE TABLE users (id INTEGER)", "already exists"),
        ("CREATE TABLE t (a INTEGER, a TEXT)", "duplicate column"),
        ("CREATE TABLE t (a INTEGER PRIMARY KEY, b TEXT PRIMARY KEY)", "more than one PRIMARY"),
        ("INSERT INTO users VALUES (9)", "expects 4 values"),
        ("UPDATE users SET nope = 1", "no such column"),
        ("DROP TABLE nope", "no such table"),
    ],
)
def test_semantic_errors_are_reported_clearly(db, sql, message):
    with pytest.raises((PlanError, ExecutionError), match=message):
        db.execute(sql)


# ------------------------------------------------------- transactions & DDL

def test_a_failed_statement_leaves_no_partial_rows(db):
    with pytest.raises(ExecutionError):
        db.execute("INSERT INTO users VALUES (7, 'ok', 1, TRUE), (1, 'clash', 1, TRUE)")
    assert db.execute("SELECT * FROM users WHERE id = 7").rows == [], \
        "the first row of a failed multi-row INSERT was not rolled back"


def test_a_rolled_back_create_does_not_linger_in_the_catalog(tmp_path):
    with Database(str(tmp_path / "ddl.db")) as db:
        db.execute("CREATE TABLE keep (id INTEGER PRIMARY KEY)")
        with pytest.raises(PlanError):
            db.execute("CREATE TABLE keep (id INTEGER PRIMARY KEY)")
        assert db.tables == ["keep"]
        db.execute("CREATE TABLE also (id INTEGER PRIMARY KEY)")
        assert db.tables == ["also", "keep"]


def test_statements_can_share_one_transaction(tmp_path):
    with Database(str(tmp_path / "txn.db")) as db:
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        with pytest.raises(RuntimeError):
            with db.transaction() as txn:
                db.execute("INSERT INTO t VALUES (1, 'a')", txn=txn)
                db.execute("INSERT INTO t VALUES (2, 'b')", txn=txn)
                raise RuntimeError("changed my mind")
        assert db.execute("SELECT * FROM t").rowcount == 0, "the group did not roll back"

        with db.transaction() as txn:
            db.execute("INSERT INTO t VALUES (1, 'a')", txn=txn)
            db.execute("INSERT INTO t VALUES (2, 'b')", txn=txn)
        assert db.execute("SELECT * FROM t").rowcount == 2


def test_sql_data_survives_a_crash(tmp_path):
    """The recovery guarantee, now through the SQL layer."""
    import os

    path = str(tmp_path / "crash.db")
    db = Database(path, frames=8)
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    for i in range(200):
        db.execute(f"INSERT INTO t VALUES ({i}, 'row-{i}')")
    os.close(db.disk._fd)   # no flush, no close: the process simply vanishes
    os.close(db.log._fd)
    db._closed = db.disk._closed = db.log._closed = True

    with Database(path, frames=8) as reopened:
        assert reopened.execute("SELECT * FROM t").rowcount == 200
        assert reopened.execute("SELECT v FROM t WHERE id = 199").rows == [["row-199"]]


def test_a_wrong_file_kind_is_refused(tmp_path):
    from minidb import MiniDBKV
    from minidb.errors import StorageError

    path = str(tmp_path / "kind.db")
    with MiniDBKV(path) as kv:
        kv.put(b"a", b"b")
    with pytest.raises(StorageError, match="not a SQL database"):
        Database(path)


# -------------------------------------------------------------- expressions

def test_negative_numbers(db):
    db.execute("INSERT INTO users VALUES (-5, 'neg', -1, TRUE)")
    assert db.execute("SELECT age FROM users WHERE id = -5").rows == [[-1]]
    assert "IndexScanOp" in db.explain("SELECT * FROM users WHERE id = -5")
    assert db.execute("SELECT id FROM users WHERE id < 0").rows == [[-5]]


def test_arithmetic_in_set_select_and_where(db):
    db.execute("UPDATE users SET age = age + 1 WHERE id = 1")
    assert db.execute("SELECT age FROM users WHERE id = 1").rows == [[37]]
    assert db.execute("SELECT age * 2 AS doubled FROM users WHERE id = 2").rows == [[90]]
    assert db.execute("SELECT id FROM users WHERE age - 40 > 0 ORDER BY id").rows == [[2], [3]]
    assert db.execute("SELECT 1 + 2 * 3 AS n FROM users WHERE id = 1").rows == [[7]]
    assert db.execute("SELECT (1 + 2) * 3 AS n FROM users WHERE id = 1").rows == [[9]]


def test_integer_division_truncates_toward_zero_and_null_propagates(db):
    rows = db.execute(
        "SELECT -7 / 2 AS q, -7 % 2 AS r, 7.0 / 2 AS f, age + 1 AS n FROM users WHERE id = 4"
    ).rows
    assert rows == [[-3, -1, 3.5, None]]


def test_bad_arithmetic_is_an_execution_error(db):
    with pytest.raises(ExecutionError, match="division by zero"):
        db.execute("SELECT id / 0 FROM users")
    with pytest.raises(ExecutionError, match="cannot apply"):
        db.execute("SELECT name + 1 FROM users")


def test_order_by_a_select_list_alias(db):
    rows = db.execute(
        "SELECT name AS who, age * -1 AS negated FROM users WHERE age IS NOT NULL ORDER BY negated"
    ).rows
    assert [r[0] for r in rows] == ["grace", "alan", "ada"]


def test_values_may_be_constant_expressions_but_not_columns(db):
    db.execute("INSERT INTO users VALUES (2 + 8, 'ten', 5 * 2, NOT FALSE)")
    assert db.execute("SELECT age, ok FROM users WHERE id = 10").rows == [[10, True]]
    with pytest.raises(PlanError, match="no such column"):
        db.execute("INSERT INTO users VALUES (11, name, 1, TRUE)")


@pytest.mark.parametrize(
    "predicate",
    ["id > 1 AND id > 'x'", "id = 'abc'", "id < '3'", "id >= NULL", "id = 2.5",
     "id > 1.5", "id < -0.5", f"id < {2 ** 70}"],
)
def test_literals_of_another_type_match_what_a_sequential_scan_returns(db, predicate):
    """A mixed comparison runs as text in the filter, and text order is not the order
    the index keeps numbers in ('10' < '3'), so it must never narrow the scan."""
    db.execute("INSERT INTO users VALUES (10, 'ten', 1, TRUE)")
    reference_sql = f"SELECT id FROM users WHERE ({predicate}) OR FALSE"
    assert "SeqScanOp" in db.explain(reference_sql)
    got = db.execute(f"SELECT id FROM users WHERE {predicate}").rows
    assert sorted(got) == sorted(db.execute(reference_sql).rows)


def test_a_bad_qualified_star_is_rejected_even_after_a_good_item(db):
    with pytest.raises(PlanError, match="no such table"):
        db.execute("SELECT id, nope.* FROM users")


def test_size_limits_are_reported_as_sql_errors(db):
    with pytest.raises(ExecutionError, match="row of"):
        db.execute(f"INSERT INTO users VALUES (50, '{'x' * 2000}', 1, TRUE)")
    with pytest.raises(ExecutionError, match="out of range"):
        db.execute(f"INSERT INTO users VALUES ({2 ** 63}, 'big', 1, TRUE)")
    db.execute("CREATE TABLE k (name TEXT PRIMARY KEY)")
    with pytest.raises(ExecutionError, match="exceeds the 256-byte limit"):
        db.execute(f"INSERT INTO k VALUES ('{'k' * 300}')")
    columns = ", ".join(f"column_with_a_long_name_{i} INTEGER" for i in range(60))
    with pytest.raises(PlanError, match="too large"):
        db.execute(f"CREATE TABLE wide ({columns})")
    assert db.execute("SELECT * FROM users").rowcount == 4


# ---------------------------------------------------- explicit transactions

def test_a_create_rolled_back_by_an_explicit_transaction_disappears(tmp_path):
    with Database(str(tmp_path / "ghost.db")) as db:
        with pytest.raises(RuntimeError):
            with db.transaction() as txn:
                db.execute("CREATE TABLE ghost (id INTEGER PRIMARY KEY)", txn=txn)
                raise RuntimeError
        assert db.tables == []
        with pytest.raises(PlanError, match="no such table"):
            db.execute("INSERT INTO ghost VALUES (1)")
        db.execute("CREATE TABLE ghost (id INTEGER PRIMARY KEY)")   # the name is free again


def test_a_failed_statement_aborts_its_explicit_transaction(tmp_path):
    with Database(str(tmp_path / "partial.db")) as db:
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        db.execute("INSERT INTO t VALUES (1)")
        txn = db.begin()
        with pytest.raises(ExecutionError, match="duplicate"):
            db.execute("INSERT INTO t VALUES (7), (1)", txn=txn)
        with pytest.raises(TransactionAbortedError):
            db.commit(txn)
        assert db.execute("SELECT id FROM t").rows == [[1]], "half a statement was committed"


# --------------------------------------------------------------- aggregates

def test_aggregates_over_the_whole_table(db):
    result = db.execute(
        "SELECT COUNT(*), COUNT(age), SUM(age), AVG(age), MIN(name), MAX(age) FROM users"
    )
    assert result.columns == ["count", "count", "sum", "avg", "min", "max"]
    assert result.rows == [[4, 3, 122, 122 / 3, "ada", 45]]   # NULL ages are skipped


def test_aggregates_respect_where_and_take_expressions(db):
    assert db.execute("SELECT SUM(age * 2) AS doubled FROM users WHERE ok = TRUE").rows == [[154]]


def test_aggregates_over_no_rows_still_answer(db):
    rows = db.execute("SELECT COUNT(*), SUM(age), AVG(age), MAX(age) FROM users WHERE id > 100").rows
    assert rows == [[0, None, None, None]]
    assert db.execute("SELECT ok, COUNT(*) FROM users WHERE id > 100 GROUP BY ok").rows == []


def test_group_by_ordered_by_an_alias_and_by_an_unselected_aggregate(db):
    db.execute("INSERT INTO users VALUES (5, 'barbara', 30, TRUE), (6, 'donald', NULL, FALSE)")
    rows = db.execute("SELECT ok, COUNT(*) AS n, SUM(age) FROM users GROUP BY ok ORDER BY n DESC").rows
    assert rows == [[True, 3, 107], [False, 2, 45], [None, 1, None]]   # NULLs form one group
    assert db.execute("SELECT ok FROM users GROUP BY ok ORDER BY COUNT(*)").rows == [
        [None], [False], [True]
    ]


def test_group_by_over_a_join(db):
    db.execute("CREATE TABLE orders (oid INTEGER PRIMARY KEY, uid INTEGER, total FLOAT)")
    db.execute("INSERT INTO orders VALUES (10, 1, 9.5), (11, 1, 4.5), (12, 3, 20.0)")
    rows = db.execute(
        "SELECT u.name, COUNT(*) AS placed, SUM(o.total) AS spent FROM users u "
        "JOIN orders o ON u.id = o.uid GROUP BY u.name ORDER BY spent DESC"
    ).rows
    assert rows == [["alan", 1, 20.0], ["ada", 2, 14.0]]


def test_explain_shows_the_aggregate_step(db):
    plan = db.explain("SELECT ok, COUNT(*) FROM users GROUP BY ok").splitlines()
    assert plan[:3] == ["ProjectOp", "  AggregateOp", "    SeqScanOp on users"]


@pytest.mark.parametrize(
    "sql, message",
    [
        ("SELECT name, COUNT(*) FROM users", "must appear in GROUP BY"),
        ("SELECT age FROM users GROUP BY name", "must appear in GROUP BY"),
        ("SELECT name FROM users GROUP BY name ORDER BY age", "must appear in GROUP BY"),
        ("SELECT * FROM users GROUP BY name", r"SELECT \* cannot"),
        ("SELECT name FROM users WHERE COUNT(*) > 1 GROUP BY name", "not allowed in WHERE"),
        ("SELECT SUM(COUNT(*)) FROM users", "cannot be nested"),
        ("SELECT nope, COUNT(*) FROM users GROUP BY nope", "no such column"),
        ("UPDATE users SET age = COUNT(*)", "not allowed here"),
    ],
)
def test_misused_aggregates_are_plan_errors(db, sql, message):
    with pytest.raises(PlanError, match=message):
        db.execute(sql)


def test_sum_of_text_is_an_execution_error(db):
    with pytest.raises(ExecutionError, match="SUM needs numbers"):
        db.execute("SELECT SUM(name) FROM users")
