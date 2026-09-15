"""Phase 10 acceptance: valid queries become the right AST, malformed ones raise
a ParseError with a useful message rather than a stack trace."""
import pytest

from minidb.errors import ParseError
from minidb.sql.ast import (
    BinaryExpr,
    ColumnRef,
    CreateTableStmt,
    DeleteStmt,
    DropTableStmt,
    FuncCall,
    InsertStmt,
    IsNullExpr,
    Literal,
    SelectStmt,
    Star,
    UnaryExpr,
    UpdateStmt,
)
from minidb.sql.lexer import TokenType, tokenize
from minidb.sql.parser import parse


# ------------------------------------------------------------------- lexer

def test_lexer_classifies_each_kind_of_token():
    kinds = [(t.type, t.value) for t in tokenize("SELECT a, 1, 2.5, 'hi' FROM t WHERE a >= 3;")]
    assert (TokenType.KEYWORD, "SELECT") in kinds
    assert (TokenType.IDENT, "a") in kinds
    assert (TokenType.NUMBER, "1") in kinds
    assert (TokenType.NUMBER, "2.5") in kinds
    assert (TokenType.STRING, "hi") in kinds
    assert (TokenType.OPERATOR, ">=") in kinds
    assert kinds[-1][0] is TokenType.EOF


def test_lexer_handles_escaped_quotes_and_comments():
    tokens = tokenize("SELECT 'it''s fine' -- trailing comment\nFROM t")
    assert tokens[1].value == "it's fine"
    assert [t.value for t in tokens if t.type is TokenType.KEYWORD] == ["SELECT", "FROM"]


def test_lexer_is_case_insensitive_for_keywords_only():
    tokens = tokenize("select Name from Users")
    assert tokens[0].value == "SELECT"
    assert tokens[1].value == "Name", "identifiers must keep their original case"
    assert tokens[3].value == "Users"


def test_lexer_rejects_a_stray_character():
    with pytest.raises(ParseError, match="unexpected character"):
        tokenize("SELECT # FROM t")


# ------------------------------------------------------------------ select

def test_select_star():
    stmt = parse("SELECT * FROM users")
    assert isinstance(stmt, SelectStmt)
    assert stmt.table == "users"
    assert isinstance(stmt.items[0].expr, Star)
    assert stmt.where is None and stmt.limit is None


def test_select_with_where_order_and_limit():
    stmt = parse("SELECT name, age FROM users WHERE age >= 18 ORDER BY name DESC LIMIT 5")
    assert [i.expr.name for i in stmt.items] == ["name", "age"]
    assert stmt.where == BinaryExpr(">=", ColumnRef("age"), Literal(18))
    assert stmt.order_by == ColumnRef("name")
    assert stmt.order_desc is True
    assert stmt.limit == 5


def test_and_binds_tighter_than_or():
    stmt = parse("SELECT * FROM t WHERE a = 1 OR b = 2 AND c = 3")
    assert stmt.where.op == "OR"
    assert stmt.where.right.op == "AND", "AND must bind tighter than OR"


def test_parentheses_override_precedence():
    stmt = parse("SELECT * FROM t WHERE (a = 1 OR b = 2) AND c = 3")
    assert stmt.where.op == "AND"
    assert stmt.where.left.op == "OR"


def test_not_and_is_null():
    stmt = parse("SELECT * FROM t WHERE NOT a = 1 AND b IS NULL AND c IS NOT NULL")
    left = stmt.where.left
    assert isinstance(left.left, UnaryExpr) and left.left.op == "NOT"
    assert left.right == IsNullExpr(ColumnRef("b"), negated=False)
    assert stmt.where.right == IsNullExpr(ColumnRef("c"), negated=True)


def test_join_with_qualified_columns():
    stmt = parse(
        "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.user_id WHERE o.total > 10"
    )
    assert stmt.alias == "u"
    assert len(stmt.joins) == 1
    join = stmt.joins[0]
    assert (join.table, join.alias) == ("orders", "o")
    # The AST keeps the alias exactly as written; resolving it to a table is the
    # executor's job, not the parser's.
    assert join.on == BinaryExpr("=", ColumnRef("id", "u"), ColumnRef("user_id", "o"))
    assert stmt.items[0].expr == ColumnRef("name", "u")


def test_inner_join_keyword_is_accepted():
    assert len(parse("SELECT * FROM a INNER JOIN b ON a.x = b.x").joins) == 1


def test_not_equal_spellings_normalise():
    for sql in ("SELECT * FROM t WHERE a <> 1", "SELECT * FROM t WHERE a != 1"):
        assert parse(sql).where == BinaryExpr("<>", ColumnRef("a"), Literal(1))


# ---------------------------------------------------------- other statements

def test_insert_with_and_without_a_column_list():
    stmt = parse("INSERT INTO t VALUES (1, 'a')")
    assert isinstance(stmt, InsertStmt) and stmt.columns is None
    assert stmt.rows == [[Literal(1), Literal("a")]]

    stmt = parse("INSERT INTO t (b, a) VALUES (1, 'x'), (2, 'y')")
    assert stmt.columns == ["b", "a"]
    assert len(stmt.rows) == 2


def test_update_and_delete():
    stmt = parse("UPDATE t SET a = 1, b = 'x' WHERE id = 3")
    assert isinstance(stmt, UpdateStmt)
    assert stmt.assignments == [("a", Literal(1)), ("b", Literal("x"))]
    assert stmt.where == BinaryExpr("=", ColumnRef("id"), Literal(3))

    stmt = parse("DELETE FROM t WHERE id = 3")
    assert isinstance(stmt, DeleteStmt) and stmt.table == "t"


def test_create_and_drop_table():
    stmt = parse(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT NOT NULL, score FLOAT, ok BOOLEAN)"
    )
    assert isinstance(stmt, CreateTableStmt)
    assert [c.name for c in stmt.columns] == ["id", "name", "score", "ok"]
    assert [c.type_name for c in stmt.columns] == ["INTEGER", "TEXT", "FLOAT", "BOOLEAN"]
    assert stmt.columns[0].primary_key and not stmt.columns[0].nullable
    assert not stmt.columns[1].nullable and not stmt.columns[1].primary_key
    assert stmt.columns[2].nullable

    assert parse("DROP TABLE t") == DropTableStmt("t")


def test_int_is_a_synonym_for_integer():
    assert parse("CREATE TABLE t (id INT)").columns[0].type_name == "INTEGER"


def test_literals_of_every_type():
    stmt = parse("SELECT * FROM t WHERE a = 1 AND b = 2.5 AND c = 'x' AND d = TRUE AND e = NULL")
    values = []

    def walk(node):
        if isinstance(node, BinaryExpr):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, Literal):
            values.append(node.value)

    walk(stmt.where)
    assert values == [1, 2.5, "x", True, None]


def test_trailing_semicolon_is_optional():
    assert parse("SELECT * FROM t;") == parse("SELECT * FROM t")


# ------------------------------------------------------------------- errors

@pytest.mark.parametrize(
    "sql, message",
    [
        ("SELECT FROM t", "expected a value or column"),
        ("SELECT * FROM", "expected a table name"),
        ("SELECT * FROM t WHERE", "expected a value or column"),
        ("INSERT INTO t VALUES 1, 2", r"expected \("),
        ("UPDATE t SET a", "expected ="),
        ("CREATE TABLE t (id)", "expected a column type"),
        ("CREATE TABLE t (id NOTATYPE)", "expected a column type"),
        ("DELETE t WHERE a = 1", "expected FROM"),
        ("SELECT * FROM t LIMIT 2.5", "LIMIT must be a whole number"),
        ("EXPLAIN SELECT * FROM t", "expected a SQL statement"),  # EXPLAIN is a CLI feature
        ("SELECT * FROM t extra junk", "unexpected"),
        ("", "expected a SQL statement"),
    ],
)
def test_malformed_sql_raises_a_readable_parse_error(sql, message):
    with pytest.raises(ParseError, match=message):
        parse(sql)


def test_parse_errors_carry_a_position():
    with pytest.raises(ParseError, match="position"):
        parse("SELECT * FROM t WHERE a = ")


def test_arithmetic_precedence_and_unary_minus():
    stmt = parse("SELECT a + b * c - -d FROM t WHERE x = -5")
    expr = stmt.items[0].expr
    assert expr.op == "-" and expr.left.op == "+" and expr.left.right.op == "*"
    assert expr.right == UnaryExpr("-", ColumnRef("d"))
    assert stmt.where == BinaryExpr("=", ColumnRef("x"), Literal(-5)), \
        "a negated numeric literal should fold into one literal"


def test_star_means_every_column_and_also_multiply():
    assert isinstance(parse("SELECT * FROM t").items[0].expr, Star)
    assert parse("SELECT a * 2 FROM t").items[0].expr == BinaryExpr("*", ColumnRef("a"), Literal(2))


# --------------------------------------------------------------- aggregates

def test_aggregate_calls_group_by_and_order_by_an_aggregate():
    stmt = parse(
        "SELECT dept, COUNT(*), SUM(salary * 2) AS total FROM emp "
        "GROUP BY dept, emp.region ORDER BY COUNT(*) DESC"
    )
    assert stmt.items[1].expr == FuncCall("COUNT", None)
    assert stmt.items[2].expr == FuncCall("SUM", BinaryExpr("*", ColumnRef("salary"), Literal(2)))
    assert stmt.items[2].alias == "total"
    assert stmt.group_by == [ColumnRef("dept"), ColumnRef("region", "emp")]
    assert stmt.order_by == FuncCall("COUNT", None) and stmt.order_desc


def test_function_names_are_case_insensitive():
    assert parse("SELECT count(x), Max(y) FROM t").items[1].expr == FuncCall("MAX", ColumnRef("y"))


@pytest.mark.parametrize(
    "sql, message",
    [
        ("SELECT LENGTH(name) FROM t", "unknown function"),
        ("SELECT SUM(*) FROM t", r"only COUNT\(\*\)"),
        ("SELECT COUNT( FROM t", "expected a value or column"),
        ("SELECT dept FROM t GROUP dept", "expected BY"),
    ],
)
def test_malformed_aggregates_are_parse_errors(sql, message):
    with pytest.raises(ParseError, match=message):
        parse(sql)
