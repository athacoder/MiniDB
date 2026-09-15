"""Phase 13 — the REPL. Read a statement, parse, plan, execute, print rows.

    python -m minidb.cli mydb.db

Statements end at a semicolon and may span several lines. Dot-commands
(.tables, .schema, .help, .exit) are handled here rather than by the parser,
the same split sqlite3's shell uses.
"""
import argparse
import re
import sys

from . import __version__
from .engine import Database, Result
from .errors import MiniDBError
from .sql.lexer import tokenize

EXPLAIN = re.compile(r"\s*EXPLAIN\s+", re.IGNORECASE)

BANNER = f"""MiniDB {__version__} — a database engine built from scratch
Type .help for commands, .exit to quit. Statements end with a semicolon."""

HELP = """\
.tables            list the tables in this database
.schema [table]    show column definitions
.stats             buffer pool and log statistics
.help              this message
.exit / .quit      leave

Anything else is SQL. Prefix a query with EXPLAIN to see its plan instead of
running it:

    CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
    INSERT INTO users VALUES (1, 'ada', 36);
    SELECT name FROM users WHERE age > 30 ORDER BY name;
    EXPLAIN SELECT name FROM users WHERE id = 1;
"""


def render(result: Result) -> str:
    """A plain box table, sized to its contents."""
    if not result.columns:
        return "(no columns)"
    cells = [[_show(v) for v in row] for row in result.rows]
    widths = [
        max(len(name), *(len(row[i]) for row in cells)) if cells else len(name)
        for i, name in enumerate(result.columns)
    ]
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [
        rule,
        "| " + " | ".join(n.ljust(w) for n, w in zip(result.columns, widths)) + " |",
        rule,
    ]
    lines += [
        "| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |" for row in cells
    ]
    lines.append(rule)
    lines.append(f"{len(cells)} row{'' if len(cells) == 1 else 's'}")
    return "\n".join(lines)


def _show(value) -> str:
    if value is None:
        return "NULL"
    if value is True:
        return "TRUE"
    if value is False:
        return "FALSE"
    return str(value)


def dot_command(db: Database, line: str) -> bool:
    """Handle a .command. Returns False when the user asked to leave."""
    parts = line.split()
    name = parts[0].lower()
    if name in (".exit", ".quit"):
        return False
    if name == ".help":
        print(HELP)
    elif name == ".tables":
        names = db.tables
        print("\n".join(names) if names else "(no tables yet)")
    elif name == ".schema":
        wanted = parts[1:] or db.tables
        for table_name in wanted:
            schema = db.catalog.get(table_name).schema
            columns = ", ".join(
                f"{c.name} {c.type.name}"
                f"{'' if c.nullable else ' NOT NULL'}"
                f"{' PRIMARY KEY' if i == schema.key_column else ''}"
                for i, c in enumerate(schema.columns)
            )
            print(f"CREATE TABLE {schema.name} ({columns});")
    elif name == ".stats":
        print(f"buffer pool frames : {db.bpm.num_frames}")
        print(f"pages on disk      : {db.disk.num_pages}")
        print(f"log written        : {db.log.end_lsn} bytes")
        print(f"log durable through: {db.log.flushed_upto} bytes")
    else:
        print(f"unknown command {name!r}; try .help")
    return True


def run_statement(db: Database, sql: str) -> None:
    sql = sql.strip().rstrip(";").strip()
    if not sql or len(tokenize(sql)) == 1:   # blank, or nothing but a comment
        return
    explain = EXPLAIN.match(sql)
    if explain:
        print(db.explain(sql[explain.end():]))
        return
    print(render(db.execute(sql)))


def split_statements(text: str) -> tuple[list[str], str]:
    """Split text at the semicolons that end statements.

    Returns the complete statements and the unfinished remainder. A semicolon
    inside a quoted string or a -- comment ends nothing.
    """
    statements, start, i, quoted = [], 0, 0, False
    while i < len(text):
        ch = text[i]
        if quoted:
            quoted = ch != "'"          # a doubled '' closes and at once reopens
        elif ch == "'":
            quoted = True
        elif text.startswith("--", i):
            newline = text.find("\n", i)
            if newline < 0:
                break
            i = newline
        elif ch == ";":
            statements.append(text[start:i])
            start = i + 1
        i += 1
    return statements, text[start:]


def _attempt(action, db: Database, text: str):
    """Run one command, reporting any failure without ending the session."""
    try:
        return action(db, text)
    except MiniDBError as exc:
        print(f"error: {exc}")
    except KeyboardInterrupt:
        print("interrupted")
    except Exception as exc:  # noqa: BLE001 - the REPL must survive anything
        print(f"internal error: {type(exc).__name__}: {exc}")
    return True


def repl(db: Database, stream=sys.stdin, interactive: bool = True) -> None:
    pending = ""
    while True:
        if interactive:
            print("   ...> " if pending.strip() else "minidb> ", end="", flush=True)
        try:
            line = stream.readline()
        except KeyboardInterrupt:   # Ctrl-C abandons the statement being typed
            pending = ""
            print()
            continue
        if not line:
            break
        if not pending.strip() and line.strip().startswith("."):
            if not _attempt(dot_command, db, line.strip()):
                break
            continue
        statements, pending = split_statements(pending + line)
        for sql in statements:
            _attempt(run_statement, db, sql)
    if pending.strip():
        _attempt(run_statement, db, pending)   # input ended without a final semicolon
    if interactive:
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniDB interactive shell")
    parser.add_argument("database", help="path to the database file (created if absent)")
    parser.add_argument("-c", "--command", help="run one statement and exit")
    parser.add_argument("--frames", type=int, default=128, help="buffer pool size")
    args = parser.parse_args(argv)

    try:
        db = Database(args.database, frames=args.frames)
    except (MiniDBError, OSError) as exc:
        print(f"error: cannot open {args.database}: {exc}", file=sys.stderr)
        return 1
    with db:
        if args.command:
            try:
                run_statement(db, args.command)
            except MiniDBError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            return 0
        interactive = sys.stdin.isatty()
        if interactive:
            print(BANNER)
        repl(db, interactive=interactive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
