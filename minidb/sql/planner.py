"""Phase 11 — AST to physical plan.

The rule set, stated as the concrete conditions the code actually checks:

  R1  Base access. Split WHERE on top-level AND. If a conjunct is
      `key_column = <literal>`, use IndexScanOp as a point lookup. Otherwise, if
      conjuncts bound the key column with <, <=, > or >=, use IndexScanOp over
      that range. Otherwise use SeqScanOp.
  R2  The whole WHERE clause still becomes a FilterOp above the scan. The index
      bounds are inclusive and OR is never pushed down, so the filter is what
      makes a narrowed scan exact rather than merely close.
  R3  Each JOIN becomes a left-deep NestedLoopJoinOp with its ON predicate.
      A literal only bounds the scan when it compares the way the index orders
      keys: a number against a numeric key, text against a text key. A mixed
      comparison ('10' < 3) runs as text in the filter, and text order is not the
      order the index keeps numbers in, so narrowing by it would drop rows.
  R4  ORDER BY sorts before projection, so it may name any base column — or,
      failing that, an alias from the select list. LIMIT applies last.

Cost-based planning — choosing between these using row-count estimates — is the
Tier 3 upgrade; every rule here is a fixed if/else.
"""
import logging

from ..catalog.catalog import Column, DataType, coerce
from ..errors import ExecutionError, PlanError
from .ast import (
    BinaryExpr,
    ColumnRef,
    CreateTableStmt,
    DeleteStmt,
    DropTableStmt,
    InsertStmt,
    Literal,
    SelectItem,
    SelectStmt,
    Star,
    UpdateStmt,
)
from .executor import (
    DDLOp,
    DeleteOp,
    FilterOp,
    IndexScanOp,
    InsertOp,
    LimitOp,
    NestedLoopJoinOp,
    Operator,
    ProjectOp,
    SeqScanOp,
    SortOp,
    UpdateOp,
)

logger = logging.getLogger("minidb.sql")

RANGE_LOW = {">", ">="}
RANGE_HIGH = {"<", "<="}


def conjuncts(expr) -> list:
    """Split a predicate on top-level AND. OR stays whole — it cannot be pushed."""
    if isinstance(expr, BinaryExpr) and expr.op == "AND":
        return conjuncts(expr.left) + conjuncts(expr.right)
    return [expr] if expr is not None else []


def _column_against_literal(expr, column: str, alias: str | None):
    """Recognise `col op literal` (or the mirror image), for one named column."""
    if not isinstance(expr, BinaryExpr) or expr.op in ("AND", "OR"):
        return None
    left, right, op = expr.left, expr.right, expr.op
    if isinstance(right, ColumnRef) and isinstance(left, Literal):
        left, right = right, left
        op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
    if not (isinstance(left, ColumnRef) and isinstance(right, Literal)):
        return None
    if left.name.lower() != column.lower():
        return None
    if left.table is not None and alias is not None and left.table.lower() != alias.lower():
        return None
    return op, right.value


def _seekable(dtype: DataType, value) -> bool:
    """Whether comparing the key with this literal follows the index's own order."""
    if isinstance(value, bool):
        return dtype is DataType.BOOLEAN
    if isinstance(value, (int, float)):
        return dtype in (DataType.INTEGER, DataType.FLOAT)
    if isinstance(value, str):
        return dtype is DataType.TEXT
    return False   # NULL: a comparison with it is never true, so there is nothing to seek


def _scan_for(table, alias: str | None, where) -> Operator:
    """R1: index scan when the key column is constrained, else a sequential scan."""
    key = table.schema.columns[table.schema.key_column]
    key_column = key.name
    low = high = None
    for conjunct in conjuncts(where):
        match = _column_against_literal(conjunct, key_column, alias)
        if match is None:
            continue
        op, value = match
        if not _seekable(key.type, value):
            continue
        try:
            # An INTEGER key with a fractional bound truncates toward zero, which
            # still yields a superset of the matching keys; the filter trims it.
            value = coerce(key.type, value)
        except ExecutionError:
            continue   # out of the key type's range; the filter alone decides
        if op == "=":
            logger.debug("index point lookup on %s.%s", table.name, key_column)
            return IndexScanOp(table, alias, low=value, high=value)
        # Bounds stay inclusive even for < and >; R2's filter removes the edge row.
        if op in RANGE_LOW:
            low = value if low is None else max(low, value)
        elif op in RANGE_HIGH:
            high = value if high is None else min(high, value)
    if low is None and high is None:
        return SeqScanOp(table, alias)
    logger.debug("index range scan on %s.%s [%r, %r]", table.name, key_column, low, high)
    return IndexScanOp(table, alias, low=low, high=high)


def plan(statement, catalog) -> Operator:
    """Turn a parsed statement into an executable operator tree."""
    if isinstance(statement, SelectStmt):
        return _plan_select(statement, catalog)
    if isinstance(statement, InsertStmt):
        return _plan_insert(statement, catalog)
    if isinstance(statement, UpdateStmt):
        return _plan_update(statement, catalog)
    if isinstance(statement, DeleteStmt):
        return _plan_delete(statement, catalog)
    if isinstance(statement, CreateTableStmt):
        return _plan_create(statement, catalog)
    if isinstance(statement, DropTableStmt):
        name = statement.table
        catalog.get(name)   # fail now, with a clear message, not mid-execution
        return DDLOp(lambda: catalog.drop_table(name), f"dropped table {name}")
    raise PlanError(f"cannot plan {type(statement).__name__}")


def _order_key(statement: SelectStmt, desc):
    """ORDER BY names a column of the FROM tables, or else an alias from the select list."""
    ref = statement.order_by
    try:
        desc.resolve(ref)
        return ref
    except PlanError:
        if ref.table is None:
            for item in statement.items:
                if item.alias is not None and item.alias.lower() == ref.name.lower():
                    return item.expr
        raise


def _plan_select(statement: SelectStmt, catalog) -> Operator:
    table = catalog.get(statement.table)
    node: Operator = _scan_for(
        table, statement.alias, None if statement.joins else statement.where
    )

    for join in statement.joins:                                  # R3
        right = catalog.get(join.table)
        node = NestedLoopJoinOp(node, SeqScanOp(right, join.alias), join.on)

    if statement.where is not None:                               # R2
        node = FilterOp(node, statement.where)

    if statement.order_by is not None:                            # R4
        node = SortOp(node, _order_key(statement, node.desc), statement.order_desc)

    node = ProjectOp(node, statement.items)

    if statement.limit is not None:
        node = LimitOp(node, statement.limit)
    return node


def _plan_insert(statement: InsertStmt, catalog) -> Operator:
    table = catalog.get(statement.table)
    order = None
    if statement.columns is not None:
        order = [table.schema.index_of(name) for name in statement.columns]
        if len(set(order)) != len(order):
            raise PlanError("the same column is listed twice in INSERT")
    return InsertOp(table, order, statement.rows)


def _plan_update(statement: UpdateStmt, catalog) -> Operator:
    table = catalog.get(statement.table)
    scan = _scan_for(table, None, statement.where)
    child = FilterOp(scan, statement.where) if statement.where is not None else scan
    assignments = [(table.schema.index_of(name), expr) for name, expr in statement.assignments]
    return UpdateOp(table, child, assignments)


def _plan_delete(statement: DeleteStmt, catalog) -> Operator:
    table = catalog.get(statement.table)
    scan = _scan_for(table, None, statement.where)
    child = FilterOp(scan, statement.where) if statement.where is not None else scan
    return DeleteOp(table, child)


def _plan_create(statement: CreateTableStmt, catalog) -> Operator:
    if catalog.has(statement.table):
        raise PlanError(f"table {statement.table!r} already exists")
    names = [c.name.lower() for c in statement.columns]
    if len(set(names)) != len(names):
        raise PlanError(f"duplicate column name in table {statement.table!r}")

    declared = [i for i, c in enumerate(statement.columns) if c.primary_key]
    if len(declared) > 1:
        raise PlanError(f"table {statement.table!r} declares more than one PRIMARY KEY")
    key_column = declared[0] if declared else 0

    columns = [
        Column(c.name, DataType.parse(c.type_name), nullable=c.nullable)
        for c in statement.columns
    ]
    name = statement.table
    return DDLOp(
        lambda: catalog.create_table(name, columns, key_column),
        f"created table {name}",
    )


def explain(node: Operator, depth: int = 0) -> str:
    """A readable plan tree — what the CLI's EXPLAIN prints."""
    label = type(node).__name__
    if isinstance(node, (SeqScanOp, IndexScanOp)):
        label += f" on {node.table.name}"
        if isinstance(node, IndexScanOp):
            key = node.table.schema.columns[node.table.schema.key_column].name
            if node.low is not None and node.low == node.high:
                label += f" ({key} = {node.low!r})"
            else:
                label += f" ({key} between {node.low!r} and {node.high!r})"
    lines = ["  " * depth + label]
    for attr in ("child", "left", "right"):
        child = getattr(node, attr, None)
        if isinstance(child, Operator):
            lines.append(explain(child, depth + 1))
    return "\n".join(lines)


__all__ = ["conjuncts", "explain", "plan"]
