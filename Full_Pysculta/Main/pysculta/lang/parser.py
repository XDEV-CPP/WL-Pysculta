"""Lexer and recursive-descent parser for the Pysculta-Pipe language."""

from __future__ import annotations

from dataclasses import dataclass, field


class ParseError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# AST
# --------------------------------------------------------------------------- #


@dataclass
class Num:
    value: float


@dataclass
class Str:
    value: str


@dataclass
class Name:
    id: str


@dataclass
class BinOp:
    op: str
    left: object
    right: object


@dataclass
class Unary:
    op: str
    operand: object


@dataclass
class Call:
    func: str
    args: list = field(default_factory=list)
    kwargs: dict = field(default_factory=dict)


@dataclass
class ListLit:
    items: list


@dataclass
class ListComp:
    expr: object
    var: str
    args: list


@dataclass
class TupleLit:
    items: list


@dataclass
class Pipe:
    base: object
    calls: list


@dataclass
class Assign:
    name: str
    expr: object


@dataclass
class Def:
    name: str
    params: list
    body: object


@dataclass
class ExprStmt:
    expr: object


# --------------------------------------------------------------------------- #
# Lexer
# --------------------------------------------------------------------------- #

_NUM_CHARS = set("0123456789.")
_IDENT_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_IDENT_BODY = _IDENT_START | set("0123456789")


class Token:
    __slots__ = ("kind", "value", "line")

    def __init__(self, kind: str, value, line: int):
        self.kind = kind
        self.value = value
        self.line = line

    def __repr__(self) -> str:  # pragma: no cover
        return f"Token({self.kind},{self.value!r})"


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    line = 1
    depth = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "\n" or ch == ";":
            i += 1
            if ch == "\n":
                line += 1
            if depth == 0:
                # a leading '|' on the next line continues the statement
                j = i
                while j < n and source[j] in " \t":
                    j += 1
                if j < n and source[j] == "|":
                    continue
                if not tokens or tokens[-1].kind == "NL":
                    continue
                tokens.append(Token("NL", "\n", line))
            continue
        if ch in "([":
            depth += 1
            tokens.append(Token("OP", ch, line))
            i += 1
            continue
        if ch in ")]":
            depth = max(0, depth - 1)
            tokens.append(Token("OP", ch, line))
            i += 1
            continue
        if ch in "\"'":
            quote = ch
            i += 1
            buf = []
            while i < n and source[i] != quote:
                if source[i] == "\\" and i + 1 < n:
                    nxt = source[i + 1]
                    buf.append({"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"'}.get(nxt, nxt))
                    i += 2
                    continue
                if source[i] == "\n":
                    raise ParseError(f"line {line}: unterminated string")
                buf.append(source[i])
                i += 1
            if i >= n:
                raise ParseError(f"line {line}: unterminated string")
            i += 1
            tokens.append(Token("STR", "".join(buf), line))
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            while i < n and source[i].isdigit():
                i += 1
            if i < n and source[i] == ".":
                i += 1
                while i < n and source[i].isdigit():
                    i += 1
            if i < n and source[i] in "eE":
                j = i + 1
                if j < n and source[j] in "+-":
                    j += 1
                if j < n and source[j].isdigit():
                    i = j
                    while i < n and source[i].isdigit():
                        i += 1
            tokens.append(Token("NUM", float(source[start:i]), line))
            continue
        if ch in _IDENT_START:
            start = i
            while i < n and source[i] in _IDENT_BODY:
                i += 1
            tokens.append(Token("IDENT", source[start:i], line))
            continue
        if ch in "|=+-*/%(),:<>!":
            tokens.append(Token("OP", ch, line))
            i += 1
            continue
        raise ParseError(f"line {line}: unexpected character {ch!r}")
    if tokens and tokens[-1].kind != "NL":
        tokens.append(Token("NL", "\n", line))
    tokens.append(Token("EOF", None, line))
    return tokens


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


class Parser:
    def __init__(self, source: str):
        self.tokens = tokenize(source)
        self.pos = 0

    # -- helpers ----------------------------------------------------------- #
    @property
    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def match_op(self, value: str) -> bool:
        if self.cur.kind == "OP" and self.cur.value == value:
            self.pos += 1
            return True
        return False

    def expect_op(self, value: str) -> Token:
        if self.cur.kind != "OP" or self.cur.value != value:
            raise ParseError(f"line {self.cur.line}: expected '{value}', got {self._describe()}")
        return self.advance()

    def _describe(self) -> str:
        tok = self.cur
        if tok.kind == "EOF":
            return "end of input"
        if tok.kind == "NL":
            return "end of line"
        return repr(tok.value)

    def skip_newlines(self) -> None:
        while self.cur.kind == "NL":
            self.pos += 1

    # -- entry ------------------------------------------------------------- #
    def parse(self) -> list:
        stmts = []
        self.skip_newlines()
        while self.cur.kind != "EOF":
            stmts.append(self.parse_statement())
            self.skip_newlines()
        return stmts

    def parse_statement(self):
        if self.cur.kind == "IDENT" and self.cur.value == "def":
            return self.parse_def()
        if self.cur.kind == "IDENT" and self.peek().kind == "OP" and self.peek().value == "=":
            name = self.advance().value
            self.advance()
            self.skip_newlines()
            expr = self.parse_expr()
            return Assign(name, expr)
        expr = self.parse_expr()
        return ExprStmt(expr)

    def parse_def(self):
        line = self.advance().line  # 'def'
        if self.cur.kind != "IDENT":
            raise ParseError(f"line {line}: expected a macro name after 'def'")
        name = self.advance().value
        self.expect_op("(")
        params = []
        self.skip_newlines()
        while not (self.cur.kind == "OP" and self.cur.value == ")"):
            if self.cur.kind != "IDENT":
                raise ParseError(f"line {self.cur.line}: expected a parameter name")
            pname = self.advance().value
            default = None
            if self.match_op("="):
                default = self.parse_expr()
            params.append((pname, default))
            self.skip_newlines()
            if not self.match_op(","):
                break
            self.skip_newlines()
        self.expect_op(")")
        self.skip_newlines()
        self.expect_op("=")
        self.skip_newlines()
        body = self.parse_expr()
        return Def(name, params, body)

    # -- expressions ------------------------------------------------------- #
    def parse_expr(self):
        base = self.parse_add()
        calls = []
        while True:
            save = self.pos
            self.skip_newlines()
            if self.cur.kind == "OP" and self.cur.value == "|":
                self.advance()
                self.skip_newlines()
                calls.append(self.parse_pipe_call())
            else:
                self.pos = save
                break
        return Pipe(base, calls) if calls else base

    def parse_pipe_call(self) -> Call:
        if self.cur.kind != "IDENT":
            raise ParseError(f"line {self.cur.line}: expected an operator after '|'")
        name = self.advance().value
        if not (self.cur.kind == "OP" and self.cur.value == "("):
            return Call(name)
        return self.parse_call_args(name)

    def parse_add(self):
        node = self.parse_mul()
        while self.cur.kind == "OP" and self.cur.value in ("+", "-"):
            op = self.advance().value
            right = self.parse_mul()
            node = BinOp(op, node, right)
        return node

    def parse_mul(self):
        node = self.parse_unary()
        while self.cur.kind == "OP" and self.cur.value in ("*", "/", "%"):
            op = self.advance().value
            right = self.parse_unary()
            node = BinOp(op, node, right)
        return node

    def parse_unary(self):
        if self.cur.kind == "OP" and self.cur.value in ("+", "-"):
            op = self.advance().value
            return Unary(op, self.parse_unary())
        return self.parse_atom()

    def parse_atom(self):
        tok = self.cur
        if tok.kind == "NUM":
            self.advance()
            return Num(tok.value)
        if tok.kind == "STR":
            self.advance()
            return Str(tok.value)
        if tok.kind == "IDENT":
            self.advance()
            if self.cur.kind == "OP" and self.cur.value == "(":
                return self.parse_call_args(tok.value)
            return Name(tok.value)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            self.skip_newlines()
            items = []
            while not (self.cur.kind == "OP" and self.cur.value == ")"):
                items.append(self.parse_expr())
                self.skip_newlines()
                if not self.match_op(","):
                    break
                self.skip_newlines()
            self.expect_op(")")
            if len(items) == 1:
                return items[0]
            return TupleLit(items)
        if tok.kind == "OP" and tok.value == "[":
            return self.parse_list()
        raise ParseError(f"line {tok.line}: unexpected {self._describe()}")

    def parse_list(self):
        self.expect_op("[")
        self.skip_newlines()
        if self.cur.kind == "OP" and self.cur.value == "]":
            self.advance()
            return ListLit([])
        first = self.parse_expr()
        self.skip_newlines()
        if self.cur.kind == "IDENT" and self.cur.value == "for":
            self.advance()
            if self.cur.kind != "IDENT":
                raise ParseError(f"line {self.cur.line}: expected a loop variable")
            var = self.advance().value
            if not (self.cur.kind == "IDENT" and self.cur.value == "in"):
                raise ParseError(f"line {self.cur.line}: expected 'in' in a comprehension")
            self.advance()
            if not (self.cur.kind == "IDENT" and self.cur.value == "range"):
                raise ParseError(f"line {self.cur.line}: comprehensions need range(...)")
            self.advance()
            self.expect_op("(")
            args = []
            self.skip_newlines()
            while not (self.cur.kind == "OP" and self.cur.value == ")"):
                args.append(self.parse_expr())
                self.skip_newlines()
                if not self.match_op(","):
                    break
                self.skip_newlines()
            self.expect_op(")")
            if not 1 <= len(args) <= 3:
                raise ParseError(f"line {self.cur.line}: range() takes 1 to 3 arguments")
            self.skip_newlines()
            self.expect_op("]")
            return ListComp(first, var, args)
        items = [first]
        while self.match_op(","):
            self.skip_newlines()
            if self.cur.kind == "OP" and self.cur.value == "]":
                break
            items.append(self.parse_expr())
            self.skip_newlines()
        self.expect_op("]")
        return ListLit(items)

    def parse_call_args(self, name: str) -> Call:
        self.expect_op("(")
        args = []
        kwargs = {}
        self.skip_newlines()
        while not (self.cur.kind == "OP" and self.cur.value == ")"):
            if self.cur.kind == "IDENT" and self.peek().kind == "OP" and self.peek().value == "=":
                key = self.advance().value
                self.advance()
                self.skip_newlines()
                kwargs[key] = self.parse_expr()
            else:
                args.append(self.parse_expr())
            self.skip_newlines()
            if not self.match_op(","):
                break
            self.skip_newlines()
        self.expect_op(")")
        return Call(name, args, kwargs)


def parse(source: str) -> list:
    return Parser(source).parse()
