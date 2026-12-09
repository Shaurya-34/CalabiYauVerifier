import subprocess
import sys

import mpmath as mp
import pandas as pd
import pytest
import sympy as sp
from mpmath import iv

from verifier.check2 import krawczyk as kr
from verifier.check2.model import DATA, FLUX_NAMES, X_NAMES, compile_expressions
from verifier.check2.parse import SYMBOLS, Parser, read_file
from verifier.check2.run import ROOT, check_box, check_zero, choose_rows, load_rows


def test_it_is_independent():
    """In a fresh interpreter, check2 pulls in none of the first implementation."""
    code = ("import sys, verifier.check2.run; "
            "bad = [m for m in ('flint', 'verifier.equations', 'verifier.model', "
            "'verifier.krawczyk') if m in sys.modules]; "
            "sys.exit(', '.join(bad) or 0)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_parser():
    x = SYMBOLS["Z1i"]
    assert Parser("-Zim[1]^2").parse() == -(x**2)
    assert Parser("(-1/8*I)*Zim[1]").parse() == -sp.I * x / 8
    assert Parser("{Zim[1], 2}").parse() == [x, 2]
    for bad in ("2 Zim[1]", "Zim[3]", "Sin[1]", "(Zim[1]", "Zim[1]^Zim[1]"):
        with pytest.raises(SyntaxError):
            Parser(bad).parse()


# --- toy systems: x^2 - 2 ---------------------------------------------------

def F(v):
    return [v[0] * v[0] - 2]


def J(v):
    return [[2 * v[0]]]


def test_toy_existence():
    with mp.workdps(60):
        proved, X = kr.prove(F, J, [mp.sqrt(2)])
        assert proved and kr.lower(X[0]) < mp.sqrt(2) < kr.upper(X[0])
        assert not kr.prove(F, J, [mp.sqrt(2) + mp.mpf("1e-20")])[0]


def test_toy_exclusion():
    with mp.workdps(60):
        without = kr.exclude(F, J, [(mp.mpf("1.15"), mp.mpf("1.25"))])
        assert without["excluded"] == 1 and not without["root_found"]
        containing = kr.exclude(F, J, [(mp.mpf(1), mp.mpf(2))], depth_limit=8)
        assert containing["excluded"] < 1 and containing["root_found"]


# --- one row all the way through -------------------------------------------

@pytest.fixture(scope="module")
def row():
    chosen = choose_rows()
    index = int(chosen.row[chosen.verdict_first == "proved, within delta"].iloc[0])
    stored, fluxes = load_rows([index])[index]
    newton = pd.read_parquet(ROOT / "results" / "m2_newton.parquet")
    point = newton.point_50_digits[newton.row == index].iloc[0]
    with mp.workprec(kr.EXISTENCE_BITS):
        centre = [mp.mpf(s) for s in point.split(";")]
    return index, centre, stored, fluxes


def test_own_parse_reproduces_the_stored_V(row):
    """V = e^K (4 taui^2 DtauW DtaubW + DZbW K^-1 DZW) from check2's parser."""
    index, _, stored, fluxes = row
    files = {n: read_file(DATA / f"{n}_2.csv")
             for n in ("EK", "DtauW", "DtaubW", "DZW", "DZbW", "KZZb")}
    inverse = [files["KZZb"][0], files["KZZb"][1]]
    bar, plain = files["DZbW"][0], files["DZW"][0]
    taui = SYMBOLS["taui"]
    V = files["EK"][0] * (
        4 * taui * taui * files["DtauW"][0] * files["DtaubW"][0]
        + sum(bar[i] * inverse[i][j] * plain[j] for i in range(2) for j in range(2))
    )
    f = compile_expressions([V])
    iv.prec = 200
    zeta = iv.mpf(mp.nstr(mp.zeta(3), 50))
    [(re, _)] = f(*(iv.mpf(v) for v in stored), *(iv.mpf(v) for v in fluxes), +iv.pi, zeta)
    data = pd.concat([pd.read_parquet(ROOT / "ext/FluxVacuaSearch/data/selected_solutions"
                                      / f"part-0000{i}.parquet") for i in (0, 1)], ignore_index=True)
    assert abs(float(kr.middle(re)) / data.FunctionValue[index] - 1) < 1e-6


def test_a_row(row):
    _, centre, stored, fluxes = row
    record = check_zero(centre, stored, fluxes)
    assert record["verdict"] == "proved, within delta", record
    assert record["distance"] < 1e-2


def test_a_tampered_row(row):
    _, centre, stored, fluxes = row
    record = check_zero(centre, stored, [fluxes[0] + 1, *fluxes[1:]])
    assert record["verdict"] == "undecided" and not record["proved"]


def test_a_box_around_a_zero_is_not_ruled_out(row):
    _, _, stored, fluxes = row
    result = check_box(stored, fluxes, "1e-2", seconds=20)
    assert result["verdict"] != "ruled out" and result["excluded_fraction"] < 1
