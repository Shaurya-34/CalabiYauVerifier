"""A4, Check A: is F_susy = 0 (no instanton terms) a polynomial system?

Each D_iW is brought over one denominator; the numerator is split into real and
imaginary parts. Nothing is solved here.

    python -m experiments.a4.check_a
Writes results/a4/check_a.txt.
"""
import math

import numpy as np
import sympy as sp

from verifier import equations as eq
from verifier.model import FLUXES, RESULTS, X, load_expressions

PI, ZETA = sp.symbols("PI ZETA", real=True)  # constants, kept as symbols


def polynomial_system():
    """[(name, numerator, denominator)] with DW_i = numerator / denominator."""
    ex = load_expressions()
    out = []
    for name, expr in zip(("D_tau W", "D_Z1 W", "D_Z2 W"), [ex["DtauW"], *ex["DZW"]]):
        expr = expr.subs({sp.zeta(3): ZETA, sp.pi: PI})
        numerator, denominator = sp.fraction(sp.together(expr))
        out.append((name, numerator, denominator))
    return out


def real_and_imaginary(numerator):
    # all symbols are real, so I appears only as the unit
    real = {s: sp.Symbol(s.name, real=True) for s in X + FLUXES}
    expanded = sp.expand(numerator.subs(real))
    imaginary = expanded.coeff(sp.I)
    return sp.expand(expanded - sp.I * imaginary), imaginary, list(real.values())[:6]


def main():
    lines = ["A4, Check A: polynomial structure", "=" * 33, ""]
    degrees, polynomial = [], True
    rng = np.random.default_rng(0)
    point = {s: v for s, v in zip(X, rng.uniform(1.1, 1.9, 6))}
    flux = {s: int(v) for s, v in zip(FLUXES, rng.integers(-5, 6, 6))}
    values = {PI: math.pi, ZETA: float(sp.zeta(3)), **point, **flux}
    stored = eq.F_susy(np.array(list(point.values())), list(flux.values()))
    for k, (name, numerator, denominator) in enumerate(polynomial_system()):
        re, im, x = real_and_imaginary(numerator)
        for part, label in ((re, "Re"), (im, "Im")):
            ok = part.is_polynomial(*x) and not part.has(sp.I)
            polynomial &= bool(ok)
            degrees.append(sp.Poly(part, *x).total_degree())
            terms = len(sp.Poly(part, *x).terms())
            lines.append(f"  {label} {name}: polynomial {'yes' if ok else 'NO'},"
                         f" total degree {degrees[-1]}, {terms} monomials")
        lines.append(f"    denominator: {sp.factor(denominator)}")
        # the split form must give the verifier's value
        real_values = {s: values[o] for s, o in zip(x, X)}
        real_values |= {sp.Symbol(s.name, real=True): flux[s] for s in FLUXES}
        constants = {PI: math.pi, ZETA: float(sp.zeta(3))}
        den = complex(denominator.subs(values))
        got = complex(float(re.subs({**real_values, **constants})),
                      float(im.subs({**real_values, **constants}))) / den
        expected = complex(stored[2 * k], stored[2 * k + 1])
        assert abs(got - expected) <= 1e-9 * abs(expected), (name, got, expected)
    bezout = math.prod(degrees)
    lines += ["",
              f"ANSWER: {'YES' if polynomial else 'NO'}. After clearing denominators, F_susy = 0 is"
              " 6 real polynomial equations",
              f"in 6 variables (taur, taui, Z1r, Z1i, Z2r, Z2i), of degrees {degrees}.",
              f"Fluxes enter linearly. Bezout bound (product of the degrees): {bezout:,};",
              "the true number of complex solutions is at most this and was not computed.",
              "",
              "So the exact-recall route is open in principle: a solver that finds all complex",
              "solutions, keeping the real ones in the region, would give the complete list.",
              "Solutions where a denominator vanishes must be discarded. pi and zeta(3) stay",
              "as floating coefficients. Checked numerically against the verifier at one point."]
    text = "\n".join(lines) + "\n"
    (RESULTS / "a4").mkdir(exist_ok=True)
    (RESULTS / "a4" / "check_a.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
