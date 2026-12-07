# Flux vacua verifier

Audits the Type IIB flux vacua dataset published at
<https://github.com/Hamada-Yuta/FluxVacuaSearch>.

## Rerun everything (PowerShell, from the repository root)

The upstream repository is data only: its scripts are never run or imported.
It is not committed here. Results were produced from upstream commit
`b6f958311d3032c56da0054c2333f8ba7af373fe`.

```powershell
git clone --depth 1 https://github.com/Hamada-Yuta/FluxVacuaSearch ext/FluxVacuaSearch
```

```powershell
uv venv --python 3.11 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

```powershell
.venv\Scripts\python.exe -m verifier.m0_reproduce
```

```powershell
.venv\Scripts\python.exe -m pytest -q
```

`--depth 1` fetches whatever is newest upstream. If it is no longer the commit
above, check it out with
`git -C ext/FluxVacuaSearch fetch --depth 1 origin b6f9583` and
`git -C ext/FluxVacuaSearch checkout FETCH_HEAD`.

## Milestone 0: reproduce the stored V

`V = e^K (4 taui^2 DtauW DtaubW + DZbW . KZZb . DZW)`, assembled as in the
scan's `gradient_P.py`; the stored `FunctionValue` is `abs(V)`.

`results/m0_reproduce.csv` compares 20 rows (seed 0: 10 SUSY, 10 not).
`relative_difference` is the larger of the float64 and mpmath differences
from the stored value. Gate: all below 1e-6.

## Milestone 1: equations module

`verifier/equations.py` provides `V`, `F_susy` and `J_susy` on three back-ends
(`"float"`, `"mpmath"` 50 digits, `"arb"` 200 bits), all from the same
generated code. `x = (taur, taui, Z1r, Z1i, Z2r, Z2i)`,
`fluxes = (m1, m2, m3, n1, n2, n3)`,
`F_susy = (Re, Im)` of `D_tau W`, `D_Z1 W`, `D_Z2 W`.

The tests use seed 1 and save their rows to `results/m1_test_rows.csv`.

## Assumptions and caveats

- The two entries of `DZW` are `(D_Z1 W, D_Z2 W)`, in that order.
- pi and zeta(3) are exact here; the scan uses rounded values (see
  `verifier/model.py`). No instanton terms, as in the scan.
- `V` is `abs(V)`, as the scan stores it.
- `F_susy` is not weighted by `e^K` or the metric, so `V < 10**-4.5` does not
  imply that `|F_susy|` is small. Example: row 2910 has `V = 2.9e-5` and
  `|D_tau W|` about 200.
- The arb containment test compares against a 100-digit mpmath value, because a
  200-bit ball is narrower than the error of a 50-digit one.
- The tests sample typical rows. At extreme rows (moduli near 1e13) arb balls
  are much wider: relative radius about 4e-10 for `V` at row 23542.
