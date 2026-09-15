"""Phase 13 — the REPL surface used for the live demo."""
import io

import pytest

from minidb import Database
from minidb.cli import main, render, repl
from minidb.engine import Result


def drive(db: Database, script: str) -> str:
    """Feed a script to the REPL and capture what it printed."""
    import contextlib

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        repl(db, io.StringIO(script), interactive=False)
    return out.getvalue()


@pytest.fixture
def db(tmp_path):
    with Database(str(tmp_path / "cli.db")) as database:
        yield database


def test_render_draws_a_table_with_null_and_boolean_spellings():
    output = render(Result(["id", "name", "ok"], [[1, "ada", True], [2, None, False]]))
    assert "| id | name | ok    |" in output
    assert "| 2  | NULL | FALSE |" in output
    assert output.strip().endswith("2 rows")


def test_render_handles_an_empty_result():
    assert "0 rows" in render(Result(["a"], []))
    assert "1 row" in render(Result(["a"], [[1]]))


def test_full_session_through_the_repl(db):
    output = drive(db, """
        CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
        INSERT INTO t VALUES (1, 'ada'), (2, 'grace');
        SELECT name FROM t ORDER BY name;
        .tables
        .schema t
        EXPLAIN SELECT * FROM t WHERE id = 1;
        .exit
    """)
    assert "created table t" in output
    assert "| inserted |" in output and "| 2 " in output
    assert "ada" in output and "grace" in output
    assert "CREATE TABLE t (id INTEGER NOT NULL PRIMARY KEY, name TEXT);" in output
    assert "IndexScanOp on t (id = 1)" in output


def test_a_statement_may_span_several_lines(db):
    output = drive(db, "CREATE TABLE t (\n  id INTEGER PRIMARY KEY,\n  v TEXT\n);\nSELECT * FROM t;\n")
    assert "created table t" in output
    assert "0 rows" in output


def test_errors_do_not_kill_the_session(db):
    output = drive(db, "SELECT * FROM nope;\nSELECT bad syntax here;\nCREATE TABLE ok (id INTEGER);\n.tables\n")
    assert "error: no such table: nope" in output
    assert output.count("error:") == 2
    assert "ok" in output.splitlines()[-2:][-1] or "ok" in output


def test_unknown_dot_command_is_reported(db):
    assert "unknown command" in drive(db, ".nonsense\n")


def test_stats_command(db):
    output = drive(db, ".stats\n")
    assert "buffer pool frames" in output and "log durable through" in output


def test_command_mode_runs_one_statement(tmp_path, capsys):
    path = str(tmp_path / "one.db")
    assert main([path, "-c", "CREATE TABLE t (id INTEGER PRIMARY KEY)"]) == 0
    assert "created table t" in capsys.readouterr().out

    assert main([path, "-c", "INSERT INTO t VALUES (1)"]) == 0
    capsys.readouterr()
    assert main([path, "-c", "SELECT * FROM t"]) == 0
    assert "| 1 " in capsys.readouterr().out


def test_command_mode_reports_failure_with_a_nonzero_exit(tmp_path, capsys):
    assert main([str(tmp_path / "bad.db"), "-c", "SELECT * FROM missing"]) == 1
    assert "no such table" in capsys.readouterr().err


def test_several_statements_on_a_line_and_semicolons_inside_strings(db):
    output = drive(
        db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT); INSERT INTO t VALUES (1, 'a;b');\n"
        "SELECT v FROM t;\n",
    )
    assert "created table t" in output
    assert "| a;b |" in output


def test_explain_may_span_lines_and_input_may_end_without_a_semicolon(db):
    output = drive(
        db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY);\n"
        "EXPLAIN\nSELECT * FROM t WHERE id = 1;\n"
        "SELECT * FROM t -- no semicolon before end of input\n",
    )
    assert "IndexScanOp on t (id = 1)" in output
    assert "0 rows" in output


def test_a_failing_dot_command_does_not_end_the_session(db):
    output = drive(db, ".schema nope\nCREATE TABLE ok (id INTEGER PRIMARY KEY);\n")
    assert "error: no such table: nope" in output
    assert "created table ok" in output


def test_opening_the_wrong_kind_of_file_is_a_clean_error(tmp_path, capsys):
    from minidb import MiniDBKV

    path = str(tmp_path / "kv.db")
    with MiniDBKV(path) as kv:
        kv.put(b"a", b"b")
    assert main([path, "-c", "SELECT 1"]) == 1
    assert "not a SQL database" in capsys.readouterr().err
