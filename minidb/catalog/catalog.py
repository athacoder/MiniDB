"""Phase 9 — system catalog, the record format, and runtime table handles.

Record format (spec §9.3), the shape Postgres and SQLite both use:

    [null bitmap, ceil(ncols/8) bytes][fixed-length values][variable-length values]

Fixed-length values appear in schema order, then the variable-length ones in
schema order, each length-prefixed. A NULL column contributes nothing but its
bit, which is what keeps HeapFile schema-agnostic: it stores opaque bytes and
only this module knows how to read them against a schema.

The catalog stores one such record per user table, in a heap file of its own
whose first page id lives in the engine's header page — the bootstrapping
problem, solved by hardcoding where to start looking rather than by looking it
up in the thing being bootstrapped.
"""
import logging
import struct
from dataclasses import dataclass, field
from enum import IntEnum

from ..config import MAX_RECORD_SIZE
from ..errors import ExecutionError, PlanError
from ..index.bplus_tree import MAX_KEY_SIZE, BPlusTree, encode_int_key
from ..storage.heap_file import HeapFile
from ..types import RID

logger = logging.getLogger("minidb.catalog")


class DataType(IntEnum):
    INTEGER = 1
    FLOAT = 2
    BOOLEAN = 3
    TEXT = 4

    @classmethod
    def parse(cls, name: str) -> "DataType":
        try:
            return cls[name.upper()]
        except KeyError:
            raise PlanError(
                f"unknown type {name!r}; expected one of "
                f"{', '.join(t.name for t in cls)}"
            ) from None


FIXED_FORMAT = {
    DataType.INTEGER: "<q",
    DataType.FLOAT: "<d",
    DataType.BOOLEAN: "<B",
}


@dataclass
class Column:
    name: str
    type: DataType
    nullable: bool = True


@dataclass
class TableSchema:
    name: str
    columns: list[Column]
    heap_page_id: int = 0
    index_meta_page_id: int = 0
    key_column: int = 0          # the indexed primary key; column 0 unless declared

    def index_of(self, column_name: str) -> int:
        for i, col in enumerate(self.columns):
            if col.name.lower() == column_name.lower():
                return i
        raise PlanError(f"no such column: {column_name} in table {self.name!r}")

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


# ------------------------------------------------------------- value coding

def coerce(dtype: DataType, value):
    """Accept what SQL literals produce; reject what the column cannot hold."""
    if value is None:
        return None
    try:
        if dtype is DataType.INTEGER:
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise TypeError
            number = int(value)
            if not -(1 << 63) <= number < (1 << 63):
                raise ExecutionError(f"{value!r} is out of range for an INTEGER column")
            return number
        if dtype is DataType.FLOAT:
            return float(value)
        if dtype is DataType.BOOLEAN:
            if isinstance(value, str):
                return value.lower() in ("true", "t", "1")
            return bool(value)
        return str(value)
    except (TypeError, ValueError, OverflowError):
        raise ExecutionError(f"cannot store {value!r} in a {dtype.name} column") from None


def encode_row(schema: TableSchema, values: list) -> bytes:
    if len(values) != len(schema.columns):
        raise ExecutionError(
            f"table {schema.name!r} has {len(schema.columns)} columns, got {len(values)} values"
        )
    bitmap = bytearray((len(schema.columns) + 7) // 8)
    fixed, variable = [], []
    for i, (col, raw) in enumerate(zip(schema.columns, values)):
        value = coerce(col.type, raw)
        if value is None:
            if not col.nullable:
                raise ExecutionError(f"column {col.name!r} is NOT NULL")
            bitmap[i >> 3] |= 1 << (i & 7)
            continue
        if col.type is DataType.TEXT:
            encoded = value.encode()
            variable.append(struct.pack("<I", len(encoded)) + encoded)
        else:
            fixed.append(struct.pack(FIXED_FORMAT[col.type], value))
    return bytes(bitmap) + b"".join(fixed) + b"".join(variable)


def decode_row(schema: TableSchema, data: bytes) -> list:
    ncols = len(schema.columns)
    nbitmap = (ncols + 7) // 8
    bitmap, pos = data[:nbitmap], nbitmap
    values: list = [None] * ncols

    text_columns = []
    for i, col in enumerate(schema.columns):
        if bitmap[i >> 3] >> (i & 7) & 1:
            continue
        if col.type is DataType.TEXT:
            text_columns.append(i)      # read after every fixed-width column
            continue
        fmt = FIXED_FORMAT[col.type]
        values[i] = struct.unpack_from(fmt, data, pos)[0]
        if col.type is DataType.BOOLEAN:
            values[i] = bool(values[i])
        pos += struct.calcsize(fmt)

    for i in text_columns:
        (length,) = struct.unpack_from("<I", data, pos)
        pos += 4
        values[i] = data[pos:pos + length].decode()
        pos += length
    return values


def encode_key(dtype: DataType, value) -> bytes:
    """Index key bytes whose lexicographic order matches the column's own order."""
    value = coerce(dtype, value)
    if value is None:
        raise ExecutionError("the key column cannot be NULL")
    if dtype is DataType.INTEGER:
        return encode_int_key(value)
    if dtype is DataType.BOOLEAN:
        return b"\x01" if value else b"\x00"
    if dtype is DataType.FLOAT:
        # Flip the sign bit for positives, every bit for negatives, so that the
        # IEEE-754 bit pattern sorts the way the numbers do.
        (bits,) = struct.unpack("<Q", struct.pack("<d", value))
        bits ^= 0x8000000000000000 if not (bits >> 63) else 0xFFFFFFFFFFFFFFFF
        return bits.to_bytes(8, "big")
    key = value.encode()
    if len(key) > MAX_KEY_SIZE:
        raise ExecutionError(f"a key of {len(key)} bytes exceeds the {MAX_KEY_SIZE}-byte limit")
    return key


# ------------------------------------------------------------ serialisation

def _pack_str(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<H", len(raw)) + raw


def _unpack_str(data: bytes, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<H", data, pos)
    pos += 2
    return data[pos:pos + length].decode(), pos + length


def pack_schema(schema: TableSchema) -> bytes:
    out = [_pack_str(schema.name), struct.pack("<H", len(schema.columns))]
    for col in schema.columns:
        out.append(_pack_str(col.name))
        out.append(struct.pack("<BB", int(col.type), int(col.nullable)))
    out.append(struct.pack(
        "<IIh", schema.heap_page_id, schema.index_meta_page_id, schema.key_column
    ))
    return b"".join(out)


def unpack_schema(data: bytes) -> TableSchema:
    name, pos = _unpack_str(data, 0)
    (ncols,) = struct.unpack_from("<H", data, pos)
    pos += 2
    columns = []
    for _ in range(ncols):
        col_name, pos = _unpack_str(data, pos)
        type_id, nullable = struct.unpack_from("<BB", data, pos)
        pos += 2
        columns.append(Column(col_name, DataType(type_id), bool(nullable)))
    heap_page_id, index_meta_page_id, key_column = struct.unpack_from("<IIh", data, pos)
    return TableSchema(name, columns, heap_page_id, index_meta_page_id, key_column)


# ------------------------------------------------------------------- tables

@dataclass
class Table:
    """A schema bound to its heap file and primary-key index."""

    schema: TableSchema
    heap: HeapFile
    index: BPlusTree

    @property
    def name(self) -> str:
        return self.schema.name

    def key_of(self, values: list) -> bytes:
        column = self.schema.key_column
        return encode_key(self.schema.columns[column].type, values[column])

    def _row_bytes(self, values: list) -> bytes:
        data = encode_row(self.schema, values)
        if len(data) > MAX_RECORD_SIZE:
            raise ExecutionError(
                f"a row of {len(data)} bytes exceeds the {MAX_RECORD_SIZE}-byte limit"
            )
        return data

    def insert(self, values: list) -> RID:
        data = self._row_bytes(values)
        key = self.key_of(values)
        if self.index.search(key) is not None:
            raise ExecutionError(
                f"duplicate value for {self.schema.columns[self.schema.key_column].name!r} "
                f"in table {self.name!r}"
            )
        rid = self.heap.insert_record(data)
        self.index.insert(key, rid)
        return rid

    def delete(self, rid: RID, values: list) -> None:
        self.index.delete(self.key_of(values))
        self.heap.delete_record(rid)

    def update(self, rid: RID, old_values: list, new_values: list) -> RID:
        old_key, new_key = self.key_of(old_values), self.key_of(new_values)
        if new_key != old_key and self.index.search(new_key) is not None:
            raise ExecutionError(f"duplicate key in table {self.name!r}")
        new_rid = self.heap.insert_record(self._row_bytes(new_values))
        if new_key == old_key:
            self.index.update(old_key, new_rid)
        else:
            self.index.delete(old_key)
            self.index.insert(new_key, new_rid)
        self.heap.delete_record(rid)
        return new_rid

    def scan(self):
        """Every live row, in heap order."""
        for rid, data in self.heap.scan():
            yield rid, decode_row(self.schema, data)

    def lookup(self, key_value):
        """Point lookup on the indexed key column."""
        rid = self.index.search(encode_key(self.schema.columns[self.schema.key_column].type,
                                           key_value))
        if rid is None:
            return None
        return rid, decode_row(self.schema, self.heap.get_record(rid))

    def range(self, low, high):
        """Ordered walk of the key column between two bounds, either can be None."""
        dtype = self.schema.columns[self.schema.key_column].type
        start = None if low is None else encode_key(dtype, low)
        end = None if high is None else encode_key(dtype, high)
        for _key, rid in self.index.range_scan(start, end):
            yield rid, decode_row(self.schema, self.heap.get_record(rid))


class Catalog:
    """Every table's schema, stored in a heap file the engine can read itself."""

    def __init__(self, bpm, heap_page_id: int | None = None):
        self.bpm = bpm
        self.heap = HeapFile(bpm, first_page_id=heap_page_id)
        self._rids: dict[str, RID] = {}
        self._tables: dict[str, Table] = {}
        if heap_page_id is not None:
            self._load()

    @property
    def heap_page_id(self) -> int:
        return self.heap.first_page_id

    def reload(self) -> None:
        """Rebuild from disk — used after a transaction that ran DDL rolled back,
        so the in-memory view cannot outlive the tables it describes."""
        self._rids.clear()
        self._tables.clear()
        self._load()

    def _load(self) -> None:
        for rid, data in self.heap.scan():
            schema = unpack_schema(data)
            self._rids[schema.name.lower()] = rid
            self._tables[schema.name.lower()] = self._bind(schema)
        logger.debug("catalog loaded %d tables", len(self._tables))

    def _bind(self, schema: TableSchema) -> Table:
        return Table(
            schema=schema,
            heap=HeapFile(self.bpm, first_page_id=schema.heap_page_id),
            index=BPlusTree(self.bpm, meta_page_id=schema.index_meta_page_id),
        )

    def create_table(self, name: str, columns: list[Column], key_column: int = 0) -> Table:
        if name.lower() in self._tables:
            raise PlanError(f"table {name!r} already exists")
        if not columns:
            raise PlanError(f"table {name!r} needs at least one column")
        # The key column is the table's identity; it can never be missing.
        columns[key_column].nullable = False
        schema = TableSchema(name=name, columns=columns, key_column=key_column)
        if len(pack_schema(schema)) > MAX_RECORD_SIZE:
            raise PlanError(f"the definition of table {name!r} is too large to store")
        heap = HeapFile(self.bpm)
        index = BPlusTree(self.bpm)
        schema.heap_page_id, schema.index_meta_page_id = heap.first_page_id, index.meta_page_id
        rid = self.heap.insert_record(pack_schema(schema))
        table = Table(schema=schema, heap=heap, index=index)
        self._rids[name.lower()] = rid
        self._tables[name.lower()] = table
        logger.debug("created table %s with %d columns", name, len(columns))
        return table

    def drop_table(self, name: str) -> None:
        key = name.lower()
        if key not in self._tables:
            raise PlanError(f"no such table: {name}")
        # ponytail: the table's pages are orphaned rather than freed — there is no
        # free-page list yet. Add one before DROP becomes common.
        self.heap.delete_record(self._rids.pop(key))
        del self._tables[key]

    def get(self, name: str) -> Table:
        try:
            return self._tables[name.lower()]
        except KeyError:
            raise PlanError(f"no such table: {name}") from None

    def has(self, name: str) -> bool:
        return name.lower() in self._tables

    def table_names(self) -> list[str]:
        return sorted(t.name for t in self._tables.values())
