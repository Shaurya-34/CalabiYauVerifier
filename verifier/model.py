"""The scan's symbolic inputs and its assembly of V.

Copied from ext/FluxVacuaSearch (gradient_P.py, utils/import_helpers.py).
Nothing is imported from that repository.

One difference from the scan: pi and zeta(3) stay exact here. The scan rounds
zeta(3) to 50 digits, and calls .evalf() (15 digits) on DZW, DZbW and KZZb.
"""
import csv
import re
from pathlib import Path

import pandas as pd
import sympy as sp
from sympy.parsing.mathematica import parse_mathematica

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "ext" / "FluxVacuaSearch"
RESULTS = ROOT / "results"

X_NAMES = ["taur", "taui", "Z1r", "Z1i", "Z2r", "Z2i"]
FLUX_NAMES = ["m1", "m2", "m3", "n1", "n2", "n3"]
X = sp.symbols(X_NAMES)
FLUXES = sp.symbols(FLUX_NAMES)

SUSY_CUT = 10**-4.5

# Order matters: Zim[..] must be rewritten before m[..].
_REPLACEMENTS = [
    (r"tau1", "taur"),
    (r"tau2", "taui"),
    (r"Zre\[(\d+)\]", r"Z\1r"),
    (r"Zim\[(\d+)\]", r"Z\1i"),
    (r"m\[(\d+)\]", r"m\1"),
    (r"n\[(\d+)\]", r"n\1"),
]


def _read_cells(name):
    """Parse every CSV cell of Potential_data/<name>_2.csv, row by row."""
    with (EXT / "Potential_data" / f"{name}_2.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    parsed = []
    for row in rows:
        cells = []
        for text in row:
            for pattern, repl in _REPLACEMENTS:
                text = re.sub(pattern, repl, text)
            expr = parse_mathematica(text)
            cells.append(expr)
        parsed.append(cells)
    return parsed


def _exact_zeta(expr):
    return expr.subs(sp.Function("Zeta")(3), sp.zeta(3))


def load_expressions():
    """EK, DtauW, DtaubW (scalars), DZW, DZbW (2-lists), KZZb (2x2 Matrix)."""
    out = {}
    for name in ("EK", "DtauW", "DtaubW"):
        out[name] = _exact_zeta(_read_cells(name)[0][0])
    for name in ("DZW", "DZbW"):
        out[name] = [_exact_zeta(e) for e in _read_cells(name)[0][0]]
    out["KZZb"] = sp.Matrix(
        [[_exact_zeta(e) for e in row[0]] for row in _read_cells("KZZb")]
    )
    return out


def build_V(ex):
    """V as assembled in gradient_P.py. Complex-valued as an expression;
    the scan records abs(V)."""
    taui = X[1]
    Vtau = 4 * taui**2 * ex["DtauW"] * ex["DtaubW"]
    Vcs = (sp.Matrix([ex["DZbW"]]) * ex["KZZb"] * sp.Matrix(ex["DZW"]))[0]
    return ex["EK"] * (Vtau + Vcs)


def load_dataset():
    parts = [EXT / "data" / "selected_solutions" / f"part-0000{i}.parquet" for i in (0, 1)]
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
