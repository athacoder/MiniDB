"""Phase 13 — the REPL. Read a statement, parse, plan, execute, print rows.

    python -m minidb.cli mydb.db

Statements end at a semicolon and may span several lines. Dot-commands
(.tables, .schema, .help, .exit) are handled here rather than by the parser,
the same split sqlite3's shell uses.
"""
import argparse
import sys

from . import __version__
from .engine import Database, Result
from .errors import MiniDBError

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
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return
    if stripped.upper().startswith("EXPLAIN "):
        print(db.explain(stripped[len("EXPLAIN "):]))
        return
    result = db.execute(stripped)
    print(render(result))


def repl(db: Database, stream=sys.stdin, interactive: bool = True) -> None:
    buffer: list[str] = []
    while True:
        if interactive:
            print("minidb> " if not buffer else "   ...> ", end="", flush=True)
        line = stream.readline()
        if not line:
            break
        stripped = line.strip()
        if not buffer and stripped.startswith("."):
            if not dot_command(db, stripped):
                break
            continue
        if not stripped and not buffer:
            continue
        buffer.append(line)
        if ";" not in line:
            continue   # keep reading; the statement is not finished
        statement = "".join(buffer)
        buffer = []
        try:
            run_statement(db, statement)
        except MiniDBError as exc:
            print(f"error: {exc}")
        except Exception as exc:  # noqa: BLE001 - the REPL must survive anything
            print(f"internal error: {type(exc).__name__}: {exc}")
    if interactive:
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniDB interactive shell")
    parser.add_argument("database", help="path to the database file (created if absent)")
    parser.add_argument("-c", "--command", help="run one statement and exit")
    parser.add_argument("--frames", type=int, default=128, help="buffer pool size")
    args = parser.parse_args(argv)

    with Database(args.database, frames=args.frames) as db:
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
