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
.venv\Scripts\python.exe -m verifier.susy_diagnostics
```

```powershell
.venv\Scripts\python.exe -m verifier.m2_newton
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

## SUSY row diagnostics

`results/susy_diagnostics.parquet` has one line per SUSY row (127,241):
`F2` (unweighted `|F_susy|^2`), `DtauW2`, `expK`, `G = V/e^K` (the
metric-weighted norm of `DW`), `taui`, `Z1i`, `Z2i`, `max_abs_coord`.

On the 78 rows with `F2 > 1`, `V` is small because `e^K` is small, not because
`DW` is near 0:

| median | other SUSY rows | `F2 > 1` |
|---|---|---|
| `e^K` | 1.2e-2 | 6.2e-8 |
| `G` | 1.6e-4 | 3.9e2 |

With the other rows' median `e^K`, none of the 78 would be below the cut. On
the 7 rows with `F2 > 100`, `|D_tau W|^2` is nearly all of `F2` and `taui` is
tiny, so the inverse metric `4 taui^2` hides it too.

`F2 > 1` does not find all such rows: 464 SUSY rows have `G > 1` and `F2 <= 1`.

## Milestone 2: 50-digit Newton on `F_susy = 0`

`results/m2_rows.csv` lists 1,000 random SUSY rows (seed 1) and the 78 suspect
rows. `results/m2_newton.parquet` has the outcome of each.

| status | random | suspect |
|---|---|---|
| converged | 994 | 19 |
| diverged | 1 | 39 |
| left region | 2 | 20 |
| singular | 0 | 0 |
| max steps | 3 | 0 |

Converged random rows moved by a median of 5e-4 (relative), at most 6e-2; 309
moved more than 1e-3. No row has a huge or non-finite float64 gradient.

A converged point is a numerical zero, not yet a proof that a zero exists. A
failed row is not a proof that none exists.

A one-off damped least-squares follow-up on the failed rows (not part of the
code here): five of the six random ones settle where `|F|` is stationary but
not zero (`|F|` 2e-3 to 7e-3); the sixth and 37 suspect rows run off towards
large `taui` and `Im Z`; the other 21 were still creeping after 400 iterations.

Choices made here (assumptions):

- "Diverged": one step longer than `1e3 * max(1, |x_stored_i|)` in some
  coordinate.
- "Singular": mpmath's LU reports a numerically singular matrix.
- "Left region": the run ends at the first step that would make `taui`, `Z1i`
  or `Z2i` non-positive; no damping.
- Gradient "huge": some `|dV/dx_i| > 0.1`, the scan's acceptance threshold.
- A row in both groups (21740) is run once and listed in each.
- `G` depends on the choice of duality frame; `V` does not.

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
