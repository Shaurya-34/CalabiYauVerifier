"""V, the SUSY equations and their Jacobian, on three back-ends.

    x      = (taur, taui, Z1r, Z1i, Z2r, Z2i)
    fluxes = (m1, m2, m3, n1, n2, n3)
    backend = "float"  numpy float64; x and fluxes may be arrays of rows
            = "mpmath" MP_DPS digits
            = "arb"    python-flint balls at ARB_BITS bits (or `bits`); the
                       entries of x may be floats or arb balls (a box)

All three run the same generated code; only the number type differs. Complex
arithmetic uses complex/mpc/acb, and real and imaginary parts are taken at the
end (x and the fluxes are real, so Re commutes with d/dx).
"""
from functools import lru_cache

import flint
import mpmath as mp
import numpy as np
import sympy as sp

from .model import FLUXES, X, build_V, load_expressions

MP_DPS = 50
ARB_BITS = 200


def _power(base, n, one):
    """Integer power by repeated multiplication: python-flint's ** can return
    NaN on a ball that contains 0."""
    result = base
    for _ in range(abs(n) - 1):
        result = result * base
    return result if n > 0 else one / result


def _code(e):
    """Python source for a SymPy expression; refuses anything unexpected."""
    if e.is_Symbol:
        return e.name
    if e.is_Integer:
        return f"({int(e)})"
    if e.is_Rational:
        return f"(ONE*({e.p})/{e.q})"
    if e is sp.I:
        return "I"
    if e is sp.pi:
        return "PI"
    if e == sp.zeta(3):
        return "Z3"
    if e.is_Add:
        return "(" + " + ".join(map(_code, e.args)) + ")"
    if e.is_Mul:
        return "(" + "*".join(map(_code, e.args)) + ")"
    if e.is_Pow and e.exp.is_Integer:
        return f"P({_code(e.base)}, {int(e.exp)}, ONE)"
    raise NotImplementedError(sp.srepr(e)[:200])


def _compile(exprs):
    shared, reduced = sp.cse(exprs)
    names = [s.name for s in X + FLUXES] + ["I", "PI", "Z3", "ONE"]
    lines = [f"def f({', '.join(names)}):"]
    lines += [f"    {s.name} = {_code(e)}" for s, e in shared]
    lines.append(f"    return [{', '.join(map(_code, reduced))}]")
    namespace = {"P": _power}
    exec("\n".join(lines), namespace)
    return namespace["f"]


@lru_cache(maxsize=None)
def _function(name):
    ex = load_expressions()
    if name == "V":
        return _compile([build_V(ex)])
    if name == "EK":
        return _compile([ex["EK"]])
    if name == "KZZb":
        return _compile(list(ex["KZZb"]))
    if name == "dV":
        V_expr = build_V(ex)
        return _compile([sp.diff(V_expr, v) for v in X])
    DW = [ex["DtauW"], *ex["DZW"]]
    if name == "DW":
        return _compile(DW)
    return _compile([sp.diff(f, v) for f in DW for v in X])  # "dDW", row by row


def _ball(v):
    """A real ball for one coordinate. An mpf is refused: float() would round it."""
    if isinstance(v, flint.arb):
        return v
    if isinstance(v, float):
        return flint.arb(v)
    raise TypeError(f"arb back-end needs a float or an arb, got {type(v).__name__}")


def _evaluate(name, x, fluxes, backend, bits=None):
    """Complex values of the named expression list on the chosen back-end."""
    f = _function(name)
    values = [*x, *fluxes]
    if backend == "float":
        args = [np.asarray(v, dtype=np.float64) for v in values]
        out = f(*args, 1j, np.pi, 1.2020569031595942853997381615, 1.0)
        shape = np.broadcast_shapes(*(a.shape for a in args))
        return np.stack([np.broadcast_to(v, shape) for v in out]).astype(np.complex128)
    if backend == "mpmath":
        with mp.workdps(MP_DPS):
            args = [mp.mpf(v) for v in x] + [mp.mpf(int(v)) for v in fluxes]
            out = f(*args, mp.mpc(0, 1), +mp.pi, mp.zeta(3), mp.mpf(1))
            return [mp.mpc(v) for v in out]
    if backend == "arb":
        with flint.ctx.workprec(bits or ARB_BITS):
            args = [flint.acb(_ball(v)) for v in x]
            # a flux is an integer, or a ball covering a range of values
            args += [flint.acb(v) if isinstance(v, flint.arb) else flint.acb(int(v))
                     for v in fluxes]
            out = f(
                *args,
                flint.acb(0, 1),
                flint.acb(flint.arb.pi()),
                flint.acb(flint.arb(3).zeta()),
                flint.acb(1),
            )
            return [flint.acb(0) + v for v in out]
    raise ValueError(f"unknown backend {backend!r}")


def V(x, fluxes, backend="float"):
    """abs(V), the quantity the scan stores in FunctionValue."""
    value = _evaluate("V", x, fluxes, backend)[0]
    if backend == "float":
        return np.abs(value)
    if backend == "mpmath":
        with mp.workdps(MP_DPS):
            return abs(value)
    with flint.ctx.workprec(ARB_BITS):
        return abs(value)


def expK(x):
    """e^K in float64 (the EK file). It does not depend on the fluxes."""
    return _evaluate("EK", x, [0] * 6, "float")[0].real


def grad_V(x, fluxes):
    """dV/dx in float64, as the scan takes it: the real part of the symbolic
    derivative of the complex V."""
    return _evaluate("dV", x, fluxes, "float").real


def _split(z, backend, bits=None):
    """[Re z0, Im z0, Re z1, Im z1, ...]"""
    if backend == "mpmath":
        with mp.workdps(MP_DPS):
            return [part for v in z for part in (v.real, v.imag)]
    with flint.ctx.workprec(bits or ARB_BITS):
        return [part for v in z for part in (v.real, v.imag)]


def F_susy(x, fluxes, backend="float", bits=None):
    """(Re, Im) of D_tau W, D_Z1 W, D_Z2 W: 6 real numbers."""
    z = _evaluate("DW", x, fluxes, backend, bits)
    if backend == "float":
        return np.stack([z.real, z.imag], axis=1).reshape((6,) + z.shape[1:])
    return _split(z, backend, bits)


def inverse_metric_Z(x, bits=None):
    """The 2x2 inverse Kahler metric K^{Z Zbar} (the KZZb file) as arb balls.
    It does not depend on the fluxes."""
    a, b, c, d = _split(_evaluate("KZZb", x, [0] * 6, "arb", bits), "arb", bits)[0::2]
    return [[a, b], [c, d]]


def J_susy(x, fluxes, backend="float", bits=None):
    """6x6 Jacobian dF_susy[i] / dx[j]."""
    z = _evaluate("dDW", x, fluxes, backend, bits)
    if backend == "float":
        z = z.reshape((3, 6) + z.shape[1:])
        return np.stack([z.real, z.imag], axis=1).reshape((6, 6) + z.shape[2:])
    rows = []
    for i in range(3):
        parts = _split(z[6 * i : 6 * i + 6], backend, bits)
        rows += [parts[0::2], parts[1::2]]
    return rows
