"""Phase 10 — regex tokenizer producing the stream the parser walks."""
import re
from dataclasses import dataclass
from enum import Enum, auto

from ..errors import ParseError

KEYWORDS = {
    "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "UPDATE", "SET",
    "DELETE", "CREATE", "TABLE", "DROP", "AND", "OR", "NOT", "NULL", "ORDER",
    "BY", "LIMIT", "JOIN", "INNER", "ON", "AS", "ASC", "DESC", "TRUE", "FALSE", "GROUP",
    "PRIMARY", "KEY", "IS", "INTEGER", "INT", "FLOAT", "TEXT", "BOOLEAN",
}


class TokenType(Enum):
    KEYWORD = auto()
    IDENT = auto()
    NUMBER = auto()
    STRING = auto()
    OPERATOR = auto()
    PUNCT = auto()
    EOF = auto()


@dataclass(frozen=True)
class Token:
    type: TokenType
    value: str
    position: int

    def __str__(self) -> str:
        return f"{self.value!r}" if self.type is not TokenType.EOF else "end of input"


_MASTER = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<COMMENT>--[^\n]*)
  | (?P<NUMBER>\d+\.\d+|\d+)
  | (?P<STRING>'(?:[^']|'')*')
  | (?P<IDENT>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<OPERATOR><>|!=|<=|>=|=|<|>|[-+/%])
  | (?P<PUNCT>[(),;.*])
    """,
    re.VERBOSE,
)


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    while pos < len(sql):
        match = _MASTER.match(sql, pos)
        if match is None:
            raise ParseError(f"unexpected character {sql[pos]!r} at position {pos}")
        kind = match.lastgroup
        text = match.group()
        pos = match.end()
        if kind in ("WS", "COMMENT"):
            continue
        if kind == "IDENT":
            upper = text.upper()
            if upper in KEYWORDS:
                tokens.append(Token(TokenType.KEYWORD, upper, match.start()))
            else:
                tokens.append(Token(TokenType.IDENT, text, match.start()))
        elif kind == "STRING":
            # SQL escapes a quote by doubling it.
            tokens.append(
                Token(TokenType.STRING, text[1:-1].replace("''", "'"), match.start())
            )
        else:
            tokens.append(Token(TokenType[kind], text, match.start()))
    tokens.append(Token(TokenType.EOF, "", len(sql)))
    return tokens
