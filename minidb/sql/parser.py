"""Phase 10 — recursive descent parser: one function per grammar rule.

    statement    := select | insert | update | delete | create | drop
    select       := SELECT select_list FROM table (join)* (WHERE expr)?
                    (GROUP BY column (, column)*)? (ORDER BY expr (ASC|DESC)?)? (LIMIT n)?
    join         := (INNER)? JOIN table ON expr
    insert       := INSERT INTO table ( (cols) )? VALUES (vals) (, (vals))*
    update       := UPDATE table SET assignments (WHERE expr)?
    delete       := DELETE FROM table (WHERE expr)?
    create       := CREATE TABLE table (column_defs)
    drop         := DROP TABLE table

    expr           := or_expr
    or_expr        := and_expr (OR and_expr)*
    and_expr       := not_expr (AND not_expr)*
    not_expr       := NOT not_expr | comparison
    comparison     := additive ((= <> != < <= > >=) additive | IS (NOT)? NULL)?
    additive       := multiplicative ((+ | -) multiplicative)*
    multiplicative := unary ((* | / | %) unary)*
    unary          := (- | +) unary | primary
    primary        := literal | aggregate | column_ref | ( or_expr )
    aggregate      := (COUNT | SUM | AVG | MIN | MAX) ( expr ) | COUNT ( * )
"""
from ..errors import ParseError
from .ast import (
    BinaryExpr,
    ColumnDef,
    ColumnRef,
    CreateTableStmt,
    DeleteStmt,
    DropTableStmt,
    FuncCall,
    InsertStmt,
    IsNullExpr,
    JoinClause,
    Literal,
    SelectItem,
    SelectStmt,
    Star,
    Statement,
    UnaryExpr,
    UpdateStmt,
)
from .lexer import Token, TokenType, tokenize

COMPARISONS = {"=", "<>", "!=", "<", "<=", ">", ">="}
AGGREGATES = {"COUNT", "SUM", "AVG", "MIN", "MAX"}
TYPE_KEYWORDS = {"INTEGER", "INT", "FLOAT", "TEXT", "BOOLEAN"}


class Parser:
    def __init__(self, sql: str):
        self.sql = sql
        self.tokens = tokenize(sql)
        self.pos = 0

    # ------------------------------------------------------------ plumbing

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def _check(self, type_: TokenType, value: str | None = None) -> bool:
        token = self.current
        if token.type is not type_:
            return False
        return value is None or token.value.upper() == value.upper()

    def _match(self, type_: TokenType, value: str | None = None) -> bool:
        if self._check(type_, value):
            self.pos += 1
            return True
        return False

    def _expect(self, type_: TokenType, value: str | None = None) -> Token:
        if not self._check(type_, value):
            wanted = value if value else type_.name.lower()
            raise ParseError(
                f"expected {wanted} but found {self.current} "
                f"at position {self.current.position}"
            )
        return self._advance()

    def _identifier(self, what: str) -> str:
        token = self.current
        if token.type is not TokenType.IDENT:
            raise ParseError(
                f"expected {what} but found {token} at position {token.position}"
            )
        self.pos += 1
        return token.value

    # ----------------------------------------------------------- statements

    def parse(self) -> Statement:
        statement = self.parse_statement()
        self._match(TokenType.PUNCT, ";")
        if self.current.type is not TokenType.EOF:
            raise ParseError(
                f"unexpected {self.current} after the statement "
                f"at position {self.current.position}"
            )
        return statement

    def parse_statement(self) -> Statement:
        token = self.current
        if token.type is not TokenType.KEYWORD:
            raise ParseError(f"expected a SQL statement but found {token}")
        handlers = {
            "SELECT": self._select,
            "INSERT": self._insert,
            "UPDATE": self._update,
            "DELETE": self._delete,
            "CREATE": self._create,
            "DROP": self._drop,
        }
        handler = handlers.get(token.value)
        if handler is None:
            raise ParseError(f"unsupported statement {token.value!r}")
        return handler()

    def _select(self) -> SelectStmt:
        self._expect(TokenType.KEYWORD, "SELECT")
        items = [self._select_item()]
        while self._match(TokenType.PUNCT, ","):
            items.append(self._select_item())

        self._expect(TokenType.KEYWORD, "FROM")
        table, alias = self._table_ref()

        joins = []
        while self._check(TokenType.KEYWORD, "JOIN") or self._check(TokenType.KEYWORD, "INNER"):
            self._match(TokenType.KEYWORD, "INNER")
            self._expect(TokenType.KEYWORD, "JOIN")
            join_table, join_alias = self._table_ref()
            self._expect(TokenType.KEYWORD, "ON")
            joins.append(JoinClause(join_table, join_alias, self._expr()))

        where = self._expr() if self._match(TokenType.KEYWORD, "WHERE") else None

        group_by = []
        if self._match(TokenType.KEYWORD, "GROUP"):
            self._expect(TokenType.KEYWORD, "BY")
            group_by.append(self._column_ref())
            while self._match(TokenType.PUNCT, ","):
                group_by.append(self._column_ref())

        order_by, order_desc = None, False
        if self._match(TokenType.KEYWORD, "ORDER"):
            self._expect(TokenType.KEYWORD, "BY")
            order_by = self._expr()
            if self._match(TokenType.KEYWORD, "DESC"):
                order_desc = True
            else:
                self._match(TokenType.KEYWORD, "ASC")

        limit = None
        if self._match(TokenType.KEYWORD, "LIMIT"):
            token = self._expect(TokenType.NUMBER)
            if "." in token.value:
                raise ParseError(f"LIMIT must be a whole number, got {token.value}")
            limit = int(token.value)

        return SelectStmt(
            items, table, alias, joins, where,
            order_by=order_by, order_desc=order_desc, limit=limit, group_by=group_by,
        )

    def _select_item(self) -> SelectItem:
        if self._match(TokenType.PUNCT, "*"):
            return SelectItem(Star())
        # qualified star: t.*
        if (self.current.type is TokenType.IDENT
                and self.tokens[self.pos + 1].value == "."
                and self.tokens[self.pos + 2].value == "*"):
            table = self._advance().value
            self._advance()
            self._advance()
            return SelectItem(Star(table))
        expr = self._expr()
        alias = None
        if self._match(TokenType.KEYWORD, "AS"):
            alias = self._identifier("an alias")
        elif self.current.type is TokenType.IDENT:
            alias = self._advance().value
        return SelectItem(expr, alias)

    def _table_ref(self) -> tuple[str, str | None]:
        name = self._identifier("a table name")
        alias = None
        if self._match(TokenType.KEYWORD, "AS"):
            alias = self._identifier("an alias")
        elif self.current.type is TokenType.IDENT:
            alias = self._advance().value
        return name, alias

    def _insert(self) -> InsertStmt:
        self._expect(TokenType.KEYWORD, "INSERT")
        self._expect(TokenType.KEYWORD, "INTO")
        table = self._identifier("a table name")

        columns = None
        if self._check(TokenType.PUNCT, "(") and self._peek_is_column_list():
            self._advance()
            columns = [self._identifier("a column name")]
            while self._match(TokenType.PUNCT, ","):
                columns.append(self._identifier("a column name"))
            self._expect(TokenType.PUNCT, ")")

        self._expect(TokenType.KEYWORD, "VALUES")
        rows = [self._value_tuple()]
        while self._match(TokenType.PUNCT, ","):
            rows.append(self._value_tuple())
        return InsertStmt(table, columns, rows)

    def _peek_is_column_list(self) -> bool:
        """`INSERT INTO t (a, b) VALUES ...` versus `INSERT INTO t VALUES ...`."""
        depth, i = 0, self.pos
        while i < len(self.tokens):
            token = self.tokens[i]
            if token.value == "(":
                depth += 1
            elif token.value == ")":
                depth -= 1
                if depth == 0:
                    # A column list is followed by VALUES; a value tuple is not.
                    return self.tokens[i + 1].value.upper() == "VALUES"
            elif token.type is TokenType.EOF:
                break
            i += 1
        return False

    def _value_tuple(self) -> list:
        self._expect(TokenType.PUNCT, "(")
        values = [self._expr()]
        while self._match(TokenType.PUNCT, ","):
            values.append(self._expr())
        self._expect(TokenType.PUNCT, ")")
        return values

    def _update(self) -> UpdateStmt:
        self._expect(TokenType.KEYWORD, "UPDATE")
        table = self._identifier("a table name")
        self._expect(TokenType.KEYWORD, "SET")
        assignments = [self._assignment()]
        while self._match(TokenType.PUNCT, ","):
            assignments.append(self._assignment())
        where = self._expr() if self._match(TokenType.KEYWORD, "WHERE") else None
        return UpdateStmt(table, assignments, where)

    def _assignment(self) -> tuple[str, object]:
        column = self._identifier("a column name")
        self._expect(TokenType.OPERATOR, "=")
        return column, self._expr()

    def _delete(self) -> DeleteStmt:
        self._expect(TokenType.KEYWORD, "DELETE")
        self._expect(TokenType.KEYWORD, "FROM")
        table = self._identifier("a table name")
        where = self._expr() if self._match(TokenType.KEYWORD, "WHERE") else None
        return DeleteStmt(table, where)

    def _create(self) -> CreateTableStmt:
        self._expect(TokenType.KEYWORD, "CREATE")
        self._expect(TokenType.KEYWORD, "TABLE")
        table = self._identifier("a table name")
        self._expect(TokenType.PUNCT, "(")
        columns = [self._column_def()]
        while self._match(TokenType.PUNCT, ","):
            columns.append(self._column_def())
        self._expect(TokenType.PUNCT, ")")
        return CreateTableStmt(table, columns)

    def _column_def(self) -> ColumnDef:
        name = self._identifier("a column name")
        token = self.current
        if token.type is not TokenType.KEYWORD or token.value not in TYPE_KEYWORDS:
            raise ParseError(
                f"expected a column type for {name!r} but found {token} "
                f"at position {token.position}"
            )
        self._advance()
        type_name = "INTEGER" if token.value == "INT" else token.value

        nullable, primary_key = True, False
        while True:
            if self._match(TokenType.KEYWORD, "PRIMARY"):
                self._expect(TokenType.KEYWORD, "KEY")
                primary_key, nullable = True, False
            elif self._match(TokenType.KEYWORD, "NOT"):
                self._expect(TokenType.KEYWORD, "NULL")
                nullable = False
            elif self._match(TokenType.KEYWORD, "NULL"):
                nullable = True
            else:
                break
        return ColumnDef(name, type_name, nullable, primary_key)

    def _drop(self) -> DropTableStmt:
        self._expect(TokenType.KEYWORD, "DROP")
        self._expect(TokenType.KEYWORD, "TABLE")
        return DropTableStmt(self._identifier("a table name"))

    # ---------------------------------------------------------- expressions

    def _expr(self):
        return self._or_expr()

    def _or_expr(self):
        node = self._and_expr()
        while self._match(TokenType.KEYWORD, "OR"):
            node = BinaryExpr("OR", node, self._and_expr())
        return node

    def _and_expr(self):
        node = self._not_expr()
        while self._match(TokenType.KEYWORD, "AND"):
            node = BinaryExpr("AND", node, self._not_expr())
        return node

    def _not_expr(self):
        if self._match(TokenType.KEYWORD, "NOT"):
            return UnaryExpr("NOT", self._not_expr())
        return self._comparison()

    def _comparison(self):
        left = self._additive()
        if self._check(TokenType.OPERATOR) and self.current.value in COMPARISONS:
            op = self._advance().value
            return BinaryExpr("<>" if op == "!=" else op, left, self._additive())
        if self._match(TokenType.KEYWORD, "IS"):
            negated = self._match(TokenType.KEYWORD, "NOT")
            self._expect(TokenType.KEYWORD, "NULL")
            return IsNullExpr(left, negated)
        return left

    def _additive(self):
        node = self._multiplicative()
        while self._check(TokenType.OPERATOR) and self.current.value in ("+", "-"):
            op = self._advance().value
            node = BinaryExpr(op, node, self._multiplicative())
        return node

    def _multiplicative(self):
        node = self._unary()
        # "*" is lexed as punctuation because it also means "every column".
        while self._check(TokenType.PUNCT, "*") or (
            self._check(TokenType.OPERATOR) and self.current.value in ("/", "%")
        ):
            op = self._advance().value
            node = BinaryExpr(op, node, self._unary())
        return node

    def _unary(self):
        if self._match(TokenType.OPERATOR, "+"):
            return self._unary()
        if self._match(TokenType.OPERATOR, "-"):
            operand = self._unary()
            value = operand.value if isinstance(operand, Literal) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Fold it: `id > -5` then still compares a column with a literal,
                # which is what lets the planner use the index.
                return Literal(-value)
            return UnaryExpr("-", operand)
        return self._primary()

    def _primary(self):
        token = self.current
        if self._match(TokenType.PUNCT, "("):
            inner = self._or_expr()
            self._expect(TokenType.PUNCT, ")")
            return inner
        if token.type is TokenType.NUMBER:
            self._advance()
            return Literal(float(token.value) if "." in token.value else int(token.value))
        if token.type is TokenType.STRING:
            self._advance()
            return Literal(token.value)
        if token.type is TokenType.KEYWORD and token.value in ("TRUE", "FALSE", "NULL"):
            self._advance()
            return Literal(None if token.value == "NULL" else token.value == "TRUE")
        if token.type is TokenType.IDENT and self.tokens[self.pos + 1].value == "(":
            return self._function_call()
        if token.type is TokenType.IDENT:
            return self._column_ref()
        raise ParseError(
            f"expected a value or column but found {token} at position {token.position}"
        )

    def _function_call(self) -> FuncCall:
        token = self._advance()
        name = token.value.upper()
        if name not in AGGREGATES:
            raise ParseError(
                f"unknown function {token.value!r} at position {token.position}; "
                f"supported: {', '.join(sorted(AGGREGATES))}"
            )
        self._expect(TokenType.PUNCT, "(")
        if self._match(TokenType.PUNCT, "*"):
            if name != "COUNT":
                raise ParseError(f"{name}(*) is not valid; only COUNT(*) counts rows")
            arg = None
        else:
            arg = self._expr()
        self._expect(TokenType.PUNCT, ")")
        return FuncCall(name, arg)

    def _column_ref(self) -> ColumnRef:
        name = self._identifier("a column name")
        if self._check(TokenType.PUNCT, ".") and self.tokens[self.pos + 1].type is TokenType.IDENT:
            self._advance()
            return ColumnRef(self._identifier("a column name"), table=name)
        return ColumnRef(name)


def parse(sql: str) -> Statement:
    """Parse one SQL statement into an AST."""
    return Parser(sql).parse()
