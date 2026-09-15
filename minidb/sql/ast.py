"""Phase 10 — AST node definitions. Plain dataclasses, no behaviour."""
from dataclasses import dataclass, field
from typing import Union


# ------------------------------------------------------------- expressions

@dataclass(frozen=True)
class Literal:
    value: object          # int, float, str, bool or None


@dataclass(frozen=True)
class ColumnRef:
    name: str
    table: str | None = None

    def __str__(self) -> str:
        return f"{self.table}.{self.name}" if self.table else self.name


@dataclass(frozen=True)
class Star:
    table: str | None = None


@dataclass(frozen=True)
class BinaryExpr:
    op: str                # = <> < <= > >= AND OR
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class UnaryExpr:
    op: str                # NOT
    operand: "Expr"


@dataclass(frozen=True)
class IsNullExpr:
    operand: "Expr"
    negated: bool = False


@dataclass(frozen=True)
class FuncCall:
    """An aggregate call: COUNT(*), SUM(price * qty), MAX(name) ..."""

    name: str                  # upper case: COUNT SUM AVG MIN MAX
    arg: "Expr | None"         # None only for COUNT(*)

    def __str__(self) -> str:
        inner = "*" if self.arg is None else str(self.arg) if isinstance(self.arg, ColumnRef) else "..."
        return f"{self.name.lower()}({inner})"


Expr = Union[Literal, ColumnRef, BinaryExpr, UnaryExpr, IsNullExpr, FuncCall]


# -------------------------------------------------------------- statements

@dataclass
class ColumnDef:
    name: str
    type_name: str
    nullable: bool = True
    primary_key: bool = False


@dataclass
class JoinClause:
    table: str
    alias: str | None
    on: Expr


@dataclass
class SelectItem:
    expr: Expr
    alias: str | None = None


@dataclass
class SelectStmt:
    items: list[SelectItem]
    table: str
    alias: str | None = None
    joins: list[JoinClause] = field(default_factory=list)
    where: Expr | None = None
    order_by: Expr | None = None
    order_desc: bool = False
    limit: int | None = None
    group_by: list[ColumnRef] = field(default_factory=list)


@dataclass
class InsertStmt:
    table: str
    columns: list[str] | None       # None means "every column, in schema order"
    rows: list[list[Expr]]


@dataclass
class UpdateStmt:
    table: str
    assignments: list[tuple[str, Expr]]
    where: Expr | None = None


@dataclass
class DeleteStmt:
    table: str
    where: Expr | None = None


@dataclass
class CreateTableStmt:
    table: str
    columns: list[ColumnDef]


@dataclass
class DropTableStmt:
    table: str


Statement = Union[
    SelectStmt, InsertStmt, UpdateStmt, DeleteStmt, CreateTableStmt, DropTableStmt
]
