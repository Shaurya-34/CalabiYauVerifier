"""Mathematica text -> SymPy, for exactly the syntax of the Potential_data files.

    expr   := term  (("+" | "-") term)*
    term   := factor (("*" | "/") factor)*
    factor := ("-" | "+") factor | atom ["^" factor]
    atom   := integer | "(" expr ")" | "{" expr ("," expr)* "}"
            | name ["[" integer "]"]

Anything else is an error: there is no implicit multiplication.
"""
import csv
import re

import sympy as sp

TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z]\w*)|([-+*/^(){}\[\],]))")

# file name (with index) -> dataset column
VARIABLES = {"tau1": "taur", "tau2": "taui", "Zre1": "Z1r", "Zim1": "Z1i", "Zre2": "Z2r",
             "Zim2": "Z2i", "m1": "m1", "m2": "m2", "m3": "m3", "n1": "n1", "n2": "n2", "n3": "n3"}
SYMBOLS = {column: sp.Symbol(column) for column in VARIABLES.values()}
PI = sp.Symbol("PI")
ZETA3 = sp.Symbol("ZETA3")


def tokenize(text):
    tokens, position = [], 0
    text = text.rstrip()
    while position < len(text):
        match = TOKEN.match(text, position)
        if not match:
            raise SyntaxError(f"unexpected text at {text[position:position + 20]!r}")
        number, name, symbol = match.groups()
        tokens.append(("number", int(number)) if number else
                      ("name", name) if name else ("symbol", symbol))
        position = match.end()
    return tokens


class Parser:
    def __init__(self, text):
        self.tokens = tokenize(text)
        self.position = 0

    def peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else (None, None)

    def take(self, symbol=None):
        token = self.peek()
        if token == (None, None) or (symbol is not None and token != ("symbol", symbol)):
            raise SyntaxError(f"expected {symbol or 'more input'}, found {token[1]!r}")
        self.position += 1
        return token

    def accept(self, *symbols):
        kind, value = self.peek()
        if kind == "symbol" and value in symbols:
            self.position += 1
            return value
        return None

    def parse(self):
        result = self.expression()
        if self.position != len(self.tokens):
            raise SyntaxError(f"unread input from token {self.peek()[1]!r}")
        return result

    def expression(self):
        result = self.term()
        while operator := self.accept("+", "-"):
            right = self.term()
            result = result + right if operator == "+" else result - right
        return result

    def term(self):
        result = self.factor()
        while operator := self.accept("*", "/"):
            right = self.factor()
            result = result * right if operator == "*" else result / right
        return result

    def factor(self):
        if sign := self.accept("-", "+"):
            value = self.factor()
            return -value if sign == "-" else value
        base = self.atom()
        if self.accept("^"):
            exponent = self.factor()
            if not exponent.is_Integer:
                raise SyntaxError(f"non-integer exponent {exponent}")
            return base**exponent
        return base

    def atom(self):
        if self.accept("("):
            result = self.expression()
            self.take(")")
            return result
        if self.accept("{"):
            items = [self.expression()]
            while self.accept(","):
                items.append(self.expression())
            self.take("}")
            return items
        kind, value = self.take()
        if kind == "number":
            return sp.Integer(value)
        if kind != "name":
            raise SyntaxError(f"unexpected {value!r}")
        index = None
        if self.accept("["):
            index = self.take()[1]
            self.take("]")
        if value == "Pi" and index is None:
            return PI
        if value == "I" and index is None:
            return sp.I
        if value == "Zeta" and index == 3:
            return ZETA3
        key = value if index is None else f"{value}{index}"
        if key not in VARIABLES:
            raise SyntaxError(f"unknown name {key!r}")
        return SYMBOLS[VARIABLES[key]]


def read_file(path):
    """The cells of one Potential_data file, parsed, in reading order."""
    with open(path, newline="") as handle:
        return [Parser(cell).parse() for row in csv.reader(handle) for cell in row]
