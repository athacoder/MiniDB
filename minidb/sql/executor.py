"""Phase 12 — Volcano/iterator execution.

Every operator implements open()/next()/close(). next() pulls one row at a time
from its children, so an operator never knows or cares whether its input is a
table scan, an index scan, or another join — that composability is the whole
point of the model, and it is the one Postgres's executor actually uses.

Predicates follow SQL's three-valued logic: comparing against NULL yields
unknown, and WHERE keeps a row only when its predicate is definitely true.
"""
import logging
import math
from dataclasses import dataclass, field

from ..catalog.catalog import DataType, Table, coerce
from ..errors import ExecutionError, PlanError
from ..types import RID
from .ast import BinaryExpr, ColumnRef, FuncCall, IsNullExpr, Literal, Star, UnaryExpr

logger = logging.getLogger("minidb.sql")


@dataclass
class Row:
    values: list
    rid: RID | None = None       # set by single-table scans; UPDATE/DELETE need it


@dataclass
class RowDesc:
    """Which (table alias, column name) each position of a row holds."""

    columns: list[tuple[str | None, str]] = field(default_factory=list)

    def resolve(self, ref: ColumnRef) -> int:
        matches = [
            i for i, (table, name) in enumerate(self.columns)
            if name.lower() == ref.name.lower()
            and (ref.table is None or (table or "").lower() == ref.table.lower())
        ]
        if not matches:
            raise PlanError(f"no such column: {ref}")
        if len(matches) > 1:
            raise PlanError(f"ambiguous column {ref}; qualify it with a table name")
        return matches[0]

    def resolve_aggregate(self, call: FuncCall) -> int:
        """Where an AggregateOp below put this call's result."""
        key = aggregate_key(call)
        for i, (_table, name) in enumerate(self.columns):
            if name == key:
                return i
        raise PlanError(f"aggregate {call} is not allowed here")

    def labels(self) -> list[str]:
        return [name for _table, name in self.columns]

    def __add__(self, other: "RowDesc") -> "RowDesc":
        return RowDesc(self.columns + other.columns)


_NO_COLUMNS = RowDesc()
_EMPTY_ROW = Row([])


# --------------------------------------------------------------- evaluation

def _compare(op: str, left, right) -> bool | None:
    if left is None or right is None:
        return None      # unknown, per SQL's three-valued logic
    if isinstance(left, str) != isinstance(right, str):
        # Comparing a text column against a number: coerce so 'x' = 1 is False
        # rather than a TypeError out of Python.
        left, right = str(left), str(right)
    if op == "=":
        return left == right
    if op == "<>":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    raise PlanError(f"unsupported operator {op!r}")


ARITHMETIC = {"+", "-", "*", "/", "%"}


def _arithmetic(op: str, left, right):
    if left is None or right is None:
        return None
    if isinstance(left, (str, bool)) or isinstance(right, (str, bool)):
        raise ExecutionError(f"cannot apply {op} to {left!r} and {right!r}")
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if right == 0:
        raise ExecutionError("division by zero")
    if isinstance(left, int) and isinstance(right, int):
        # SQL truncates integer division toward zero; Python's // floors instead.
        quotient = abs(left) // abs(right)
        if (left < 0) != (right < 0):
            quotient = -quotient
        return quotient if op == "/" else left - right * quotient
    return left / right if op == "/" else math.fmod(left, right)


def evaluate(expr, row: Row, desc: RowDesc):
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, ColumnRef):
        return row.values[desc.resolve(expr)]
    if isinstance(expr, FuncCall):
        return row.values[desc.resolve_aggregate(expr)]
    if isinstance(expr, IsNullExpr):
        is_null = evaluate(expr.operand, row, desc) is None
        return (not is_null) if expr.negated else is_null
    if isinstance(expr, UnaryExpr):
        value = evaluate(expr.operand, row, desc)
        if expr.op == "NOT":
            return None if value is None else not value
        if expr.op == "-":
            return _arithmetic("-", 0, value)
        raise PlanError(f"unsupported unary operator {expr.op!r}")
    if isinstance(expr, BinaryExpr):
        if expr.op == "AND":
            left = evaluate(expr.left, row, desc)
            if left is False:
                return False
            right = evaluate(expr.right, row, desc)
            if right is False:
                return False
            return None if left is None or right is None else True
        if expr.op == "OR":
            left = evaluate(expr.left, row, desc)
            if left is True:
                return True
            right = evaluate(expr.right, row, desc)
            if right is True:
                return True
            return None if left is None or right is None else False
        if expr.op in ARITHMETIC:
            return _arithmetic(
                expr.op, evaluate(expr.left, row, desc), evaluate(expr.right, row, desc)
            )
        return _compare(
            expr.op, evaluate(expr.left, row, desc), evaluate(expr.right, row, desc)
        )
    raise PlanError(f"cannot evaluate {type(expr).__name__}")


def holds(expr, row: Row, desc: RowDesc) -> bool:
    """A WHERE clause keeps a row only when the predicate is definitely true."""
    return evaluate(expr, row, desc) is True


def validate(expr, desc: RowDesc) -> None:
    """Resolve every column reference up front.

    Without this an unknown or ambiguous column only fails once a row reaches
    the expression, so the same query would raise against a populated table and
    quietly succeed against an empty one.
    """
    if expr is None:
        return
    if isinstance(expr, ColumnRef):
        desc.resolve(expr)
    elif isinstance(expr, BinaryExpr):
        validate(expr.left, desc)
        validate(expr.right, desc)
    elif isinstance(expr, UnaryExpr):
        validate(expr.operand, desc)
    elif isinstance(expr, IsNullExpr):
        validate(expr.operand, desc)
    elif isinstance(expr, FuncCall):
        desc.resolve_aggregate(expr)


def aggregate_key(call: FuncCall) -> str:
    """The column name an aggregate's result travels under between operators.
    It starts with '#', which no identifier can, so it never shadows a column."""
    return f"#{call!r}"


def find_aggregates(expr, found: list) -> list:
    """Every outermost aggregate call in expr, each listed once."""
    if isinstance(expr, FuncCall):
        if expr not in found:
            found.append(expr)
    elif isinstance(expr, BinaryExpr):
        find_aggregates(expr.left, found)
        find_aggregates(expr.right, found)
    elif isinstance(expr, (UnaryExpr, IsNullExpr)):
        find_aggregates(expr.operand, found)
    return found


# ---------------------------------------------------------------- operators

class Operator:
    """open() / next() / close(), the Volcano interface."""

    desc: RowDesc

    def __init__(self):
        self._rows = None

    def _produce(self):
        raise NotImplementedError

    def open(self) -> None:
        self._rows = self._produce()

    def next(self) -> Row | None:
        if self._rows is None:
            raise ExecutionError(f"{type(self).__name__}.next() before open()")
        return next(self._rows, None)

    def close(self) -> None:
        self._rows = None

    def __iter__(self):
        self.open()
        try:
            while (row := self.next()) is not None:
                yield row
        finally:
            self.close()


class SeqScanOp(Operator):
    """Every live row of a table, in heap order."""

    def __init__(self, table: Table, alias: str | None = None):
        super().__init__()
        self.table = table
        self.alias = alias or table.name
        self.desc = RowDesc([(self.alias, c.name) for c in table.schema.columns])

    def _produce(self):
        for rid, values in self.table.scan():
            yield Row(values, rid)


class IndexScanOp(Operator):
    """Walk the primary-key B+Tree instead of the whole heap.

    `low`/`high` are inclusive bounds on the key column; both None would be a
    full ordered walk, which the planner only picks when ordering by that column.
    """

    def __init__(self, table: Table, alias: str | None = None, low=None, high=None):
        super().__init__()
        self.table = table
        self.alias = alias or table.name
        self.low, self.high = low, high
        self.desc = RowDesc([(self.alias, c.name) for c in table.schema.columns])

    def _produce(self):
        if self.low is not None and self.low == self.high:
            found = self.table.lookup(self.low)
            if found is not None:
                yield Row(found[1], found[0])
            return
        for rid, values in self.table.range(self.low, self.high):
            yield Row(values, rid)


class FilterOp(Operator):
    def __init__(self, child: Operator, predicate):
        super().__init__()
        self.child = child
        self.predicate = predicate
        self.desc = child.desc
        validate(predicate, self.desc)

    def _produce(self):
        for row in self.child:
            if holds(self.predicate, row, self.desc):
                yield row


class ProjectOp(Operator):
    def __init__(self, child: Operator, items):
        super().__init__()
        self.child = child
        self.exprs, columns = [], []
        for item in items:
            if isinstance(item.expr, Star):
                before = len(columns)
                for i, (table, name) in enumerate(child.desc.columns):
                    if item.expr.table is None or (table or "").lower() == item.expr.table.lower():
                        self.exprs.append(("index", i))
                        columns.append((table, name))
                if item.expr.table is not None and len(columns) == before:
                    raise PlanError(f"no such table in this query: {item.expr.table}")
            else:
                validate(item.expr, child.desc)
                self.exprs.append(("expr", item.expr))
                if item.alias:
                    label = item.alias
                elif isinstance(item.expr, ColumnRef):
                    label = item.expr.name
                elif isinstance(item.expr, FuncCall):
                    label = item.expr.name.lower()   # "count", as Postgres names it
                else:
                    label = "?column?"
                table = item.expr.table if isinstance(item.expr, ColumnRef) else None
                columns.append((table, label))
        self.desc = RowDesc(columns)

    def _produce(self):
        for row in self.child:
            values = [
                row.values[payload] if kind == "index" else evaluate(payload, row, self.child.desc)
                for kind, payload in self.exprs
            ]
            yield Row(values, row.rid)


class _Accumulator:
    """Running state for one aggregate over one group. Every aggregate ignores NULLs."""

    __slots__ = ("name", "count", "value")

    def __init__(self, name: str):
        self.name, self.count, self.value = name, 0, None

    def add(self, value) -> None:
        if value is None:
            return
        if self.name in ("SUM", "AVG") and isinstance(value, (str, bool)):
            raise ExecutionError(f"{self.name} needs numbers, not {value!r}")
        self.count += 1
        if self.name in ("SUM", "AVG"):
            self.value = value if self.value is None else self.value + value
        elif self.name == "MIN" and (self.value is None or _SortKey(value) < _SortKey(self.value)):
            self.value = value
        elif self.name == "MAX" and (self.value is None or _SortKey(self.value) < _SortKey(value)):
            self.value = value

    def result(self):
        if self.name == "COUNT":
            return self.count
        if self.name == "AVG":
            return None if self.count == 0 else self.value / self.count
        return self.value


class AggregateOp(Operator):
    """GROUP BY and aggregate functions.

    Consumes all of its input, then emits one row per group: the grouped columns,
    then one column per aggregate. With no GROUP BY there is exactly one group even
    when no rows arrive, because COUNT(*) over nothing is 0, not a missing answer.
    """

    def __init__(self, child: Operator, group_by: list[ColumnRef], calls: list[FuncCall]):
        super().__init__()
        self.child, self.calls = child, calls
        self.group_positions = [child.desc.resolve(ref) for ref in group_by]
        for call in calls:
            if find_aggregates(call.arg, []):
                raise PlanError(f"aggregate calls cannot be nested: {call}")
            validate(call.arg, child.desc)
        self.desc = RowDesc(
            [child.desc.columns[i] for i in self.group_positions]
            + [(None, aggregate_key(call)) for call in calls]
        )

    def _produce(self):
        # ponytail: hash aggregation holds every group in memory. Sort-based
        # aggregation over a spilled run is the upgrade if groups outgrow RAM.
        groups: dict[tuple, list[_Accumulator]] = {}
        for row in self.child:
            key = tuple(row.values[i] for i in self.group_positions)
            accumulators = groups.get(key)
            if accumulators is None:
                accumulators = groups[key] = [_Accumulator(c.name) for c in self.calls]
            for accumulator, call in zip(accumulators, self.calls):
                accumulator.add(1 if call.arg is None else evaluate(call.arg, row, self.child.desc))
        if not groups and not self.group_positions:
            groups[()] = [_Accumulator(c.name) for c in self.calls]
        for key, accumulators in groups.items():
            yield Row(list(key) + [a.result() for a in accumulators])


class NestedLoopJoinOp(Operator):
    """For every left row, rescan the right side. O(n*m), and the only join the
    spec's MVP asks for — hash and merge joins are Tier 3."""

    def __init__(self, left: Operator, right: Operator, predicate=None):
        super().__init__()
        self.left, self.right, self.predicate = left, right, predicate
        self.desc = left.desc + right.desc
        validate(predicate, self.desc)

    def _produce(self):
        # ponytail: the inner side is re-scanned per outer row. Materialise it or
        # build a hash table if joins ever get big.
        for left_row in self.left:
            for right_row in self.right:
                joined = Row(left_row.values + right_row.values)
                if self.predicate is None or holds(self.predicate, joined, self.desc):
                    yield joined


class SortOp(Operator):
    def __init__(self, child: Operator, key, descending: bool = False):
        super().__init__()
        self.child, self.key, self.descending = child, key, descending
        self.desc = child.desc
        validate(key, self.desc)

    def _produce(self):
        keyed = [(evaluate(self.key, row, self.desc), row) for row in self.child]
        # NULLs sort last ascending, first descending — one consistent rule, and
        # it keeps None out of Python's comparison operators entirely.
        keyed.sort(key=lambda pair: (pair[0] is None, _SortKey(pair[0])), reverse=self.descending)
        for _value, row in keyed:
            yield row


@dataclass(frozen=True)
class _SortKey:
    """Orders mixed types without raising: group by type name, then by value."""

    value: object

    def __lt__(self, other: "_SortKey") -> bool:
        a, b = self.value, other.value
        if a is None or b is None:
            return False
        if isinstance(a, str) != isinstance(b, str):
            return type(a).__name__ < type(b).__name__
        return a < b


class LimitOp(Operator):
    def __init__(self, child: Operator, count: int):
        super().__init__()
        self.child, self.count = child, count
        self.desc = child.desc

    def _produce(self):
        if self.count <= 0:
            return
        for i, row in enumerate(self.child, start=1):
            yield row
            if i >= self.count:
                return


# ---------------------------------------------------------------------- DML

class InsertOp(Operator):
    def __init__(self, table: Table, column_order: list[int] | None, rows: list[list]):
        super().__init__()
        self.table, self.column_order, self.rows = table, column_order, rows
        self.desc = RowDesc([(None, "inserted")])
        for exprs in rows:
            for expr in exprs:
                validate(expr, _NO_COLUMNS)   # VALUES has no row for a column name to mean

    def _produce(self):
        ncols = len(self.table.schema.columns)
        targets = self.column_order if self.column_order is not None else list(range(ncols))
        count = 0
        for exprs in self.rows:
            if len(exprs) != len(targets):
                raise ExecutionError(
                    f"table {self.table.name!r} expects {len(targets)} values, "
                    f"got {len(exprs)}"
                )
            values = [None] * ncols
            for position, expr in zip(targets, exprs):
                values[position] = evaluate(expr, _EMPTY_ROW, _NO_COLUMNS)
            self.table.insert(values)
            count += 1
        yield Row([count])


class DeleteOp(Operator):
    def __init__(self, table: Table, child: Operator):
        super().__init__()
        self.table, self.child = table, child
        self.desc = RowDesc([(None, "deleted")])

    def _produce(self):
        # Materialise first: deleting while the scan is still walking the heap
        # would be modifying the collection under the iterator.
        victims = [(row.rid, row.values) for row in self.child]
        for rid, values in victims:
            self.table.delete(rid, values)
        yield Row([len(victims)])


class UpdateOp(Operator):
    def __init__(self, table: Table, child: Operator, assignments: list[tuple[int, object]]):
        super().__init__()
        self.table, self.child, self.assignments = table, child, assignments
        self.desc = RowDesc([(None, "updated")])
        for _position, expr in assignments:
            validate(expr, child.desc)

    def _produce(self):
        targets = [(row.rid, row.values) for row in self.child]
        child_desc = self.child.desc
        for rid, values in targets:
            new_values = list(values)
            for position, expr in self.assignments:
                column = self.table.schema.columns[position]
                raw = evaluate(expr, Row(values), child_desc)
                new_values[position] = coerce(column.type, raw)
                if new_values[position] is None and not column.nullable:
                    raise ExecutionError(f"column {column.name!r} is NOT NULL")
            self.table.update(rid, values, new_values)
        yield Row([len(targets)])


class DDLOp(Operator):
    """CREATE / DROP: no rows in, one status row out."""

    def __init__(self, action, label: str):
        super().__init__()
        self.action, self.label = action, label
        self.desc = RowDesc([(None, "status")])

    def _produce(self):
        self.action()
        yield Row([self.label])


__all__ = [
    "AggregateOp", "DDLOp", "DeleteOp", "FilterOp", "IndexScanOp", "InsertOp", "LimitOp",
    "NestedLoopJoinOp", "Operator", "ProjectOp", "Row", "RowDesc", "SeqScanOp",
    "SortOp", "UpdateOp", "DataType", "evaluate", "holds", "validate",
]
