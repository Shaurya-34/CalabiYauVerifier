"""F = (D_tau W, D_Z W), its Jacobian and the Kahler metric on mpmath intervals.

SymPy expressions are turned into straight-line code on REAL intervals: each
node becomes a (real part, imaginary part) pair at compile time, with None for
an exact zero, and equal operations are emitted once. Powers are repeated
multiplication (a square is x*x).

The metric is taken from EK, K = log(EK), by differentiating twice. (The first
implementation tests the KZZb file instead.)
"""
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import sympy as sp
from mpmath import iv

from .parse import PI, SYMBOLS, ZETA3, read_file

DATA = Path(__file__).resolve().parents[2] / "ext" / "FluxVacuaSearch" / "Potential_data"
X_NAMES = ["taur", "taui", "Z1r", "Z1i", "Z2r", "Z2i"]
FLUX_NAMES = ["m1", "m2", "m3", "n1", "n2", "n3"]
ZETA_HALF_WIDTH = "5e-61"

with mp.workdps(100):
    _ZETA3_DIGITS = mp.nstr(mp.zeta(3), 100)


class Compiler:
    def __init__(self):
        self.lines = []
        self.memo = {}
        self.nodes = {}

    def emit(self, text):
        if text not in self.memo:
            self.memo[text] = f"t{len(self.memo)}"
            self.lines.append(f"    {self.memo[text]} = {text}")
        return self.memo[text]

    # operations on real parts, None meaning exactly zero
    def add(self, a, b):
        if a is None or b is None:
            return a or b
        return self.emit(f"{a} + {b}")

    def subtract(self, a, b):
        if b is None:
            return a
        return self.emit(f"-{b}" if a is None else f"{a} - {b}")

    def multiply(self, a, b):
        if a is None or b is None:
            return None
        return self.emit(f"{a} * {b}")

    # operations on (real, imaginary) pairs
    def product(self, a, b):
        return (self.subtract(self.multiply(a[0], b[0]), self.multiply(a[1], b[1])),
                self.add(self.multiply(a[0], b[1]), self.multiply(a[1], b[0])))

    def reciprocal(self, a):
        one = self.emit("number(1)")
        if a[1] is None:
            return (self.emit(f"{one} / {a[0]}"), None)
        size = self.add(self.multiply(a[0], a[0]), self.multiply(a[1], a[1]))
        return (None if a[0] is None else self.emit(f"{a[0]} / {size}"),
                self.subtract(None, self.emit(f"{a[1]} / {size}")))

    def value(self, e):
        if e not in self.nodes:
            self.nodes[e] = self._value(e)
        return self.nodes[e]

    def _value(self, e):
        if e.is_Symbol:
            return (e.name, None)
        if e.is_Integer:
            return (self.emit(f"number({int(e)})"), None)
        if e.is_Rational:
            p, q = self.emit(f"number({e.p})"), self.emit(f"number({e.q})")
            return (self.emit(f"{p} / {q}"), None)
        if e is sp.I:
            return (None, self.emit("number(1)"))
        if e.is_Add:
            re, im = None, None
            for argument in e.args:
                a = self.value(argument)
                re, im = self.add(re, a[0]), self.add(im, a[1])
            return (re, im)
        if e.is_Mul:
            result = self.value(e.args[0])
            for argument in e.args[1:]:
                result = self.product(result, self.value(argument))
            return result
        if e.is_Pow and e.exp.is_Integer:
            base = self.value(e.base)
            result = base
            for _ in range(abs(int(e.exp)) - 1):
                result = self.product(result, base)
            return result if e.exp > 0 else self.reciprocal(result)
        raise NotImplementedError(sp.srepr(e)[:200])


def compile_expressions(expressions):
    """f(taur, ..., Z2i, m1, ..., n3, PI, ZETA3) -> [(re, im), ...] intervals."""
    compiler = Compiler()
    results = [compiler.value(e) for e in expressions]
    arguments = ", ".join(X_NAMES + FLUX_NAMES + [PI.name, ZETA3.name])
    returned = ", ".join(f"({re or 'number(0)'}, {im or 'number(0)'})" for re, im in results)
    source = "\n".join([f"def f({arguments}):", *compiler.lines, f"    return [{returned}]"])
    namespace = {"number": iv.mpf}
    exec(source, namespace)
    return namespace["f"]


class Model:
    def __init__(self):
        [ek] = read_file(DATA / "EK_2.csv")
        [dtau] = read_file(DATA / "DtauW_2.csv")
        [dz] = read_file(DATA / "DZW_2.csv")
        x = [SYMBOLS[name] for name in X_NAMES]
        self.expressions = [dtau, *dz]
        derivatives = [sp.diff(f, v) for f in self.expressions for v in x]
        K = sp.log(ek)
        taui, y1, y2 = x[1], x[3], x[5]
        metric = [sp.diff(K, a, b) / 4
                  for a, b in ((taui, taui), (y1, y1), (y1, y2), (y2, y2))]
        self._F = compile_expressions(self.expressions)
        self._J = compile_expressions(derivatives)
        self._metric = compile_expressions(metric)

    @staticmethod
    def _arguments(x, fluxes):
        zeta = iv.mpf(_ZETA3_DIGITS) + iv.mpf([f"-{ZETA_HALF_WIDTH}", ZETA_HALF_WIDTH])
        return [*x, *(iv.mpf(int(v)) for v in fluxes), +iv.pi, zeta]

    def F(self, x, fluxes):
        """(Re, Im) of D_tau W, D_Z1 W, D_Z2 W at the intervals x."""
        return [part for pair in self._F(*self._arguments(x, fluxes)) for part in pair]

    def J(self, x, fluxes):
        """6x6, dF[i]/dx[j]."""
        values = self._J(*self._arguments(x, fluxes))
        return [[values[6 * i + j][part] for j in range(6)] for i in range(3) for part in (0, 1)]

    def metric(self, x):
        """g_tau_tau, g_11, g_12, g_22."""
        return [re for re, _ in self._metric(*self._arguments(x, [0] * 6))]


@lru_cache(maxsize=1)
def load():
    return Model()
