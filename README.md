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
.venv\Scripts\python.exe -m verifier.least_squares
```

```powershell
.venv\Scripts\python.exe -m verifier.checks
```

```powershell
.venv\Scripts\python.exe -m verifier.m3_krawczyk
```

```powershell
.venv\Scripts\python.exe -m verifier.m3_exclusion
```

```powershell
.venv\Scripts\python.exe -m verifier.m3_report
```

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Run them in this order: each step reads the results of the ones before it.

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
523 rows have `G > 1`; 542 have `F2 > 1` or `G > 1`.

## Whole-dataset checks

`verifier/checks.py` writes `results/checks.txt`: float64 `V` and gradient on
all 1,296,633 rows, symbolic checks of the input files, `G` computed two ways,
and float64 / mpmath / arb agreement at the stored points of all group rows
(`results/backend_agreement.csv`; no disagreement found).

## Milestone 2: 50-digit Newton on `F_susy = 0`

`results/m2_rows.csv` lists three groups: `random` (1,000 SUSY rows, seed 1),
`suspect` (the 78 with `F2 > 1`) and `suspect_G` (the 542 with `F2 > 1` or
`G > 1`, which contains `suspect`). `results/m2_newton.parquet` has the outcome
of each.

| status | random | suspect | suspect_G |
|---|---|---|---|
| converged | 994 | 19 | 361 |
| diverged | 1 | 39 | 157 |
| left region | 2 | 20 | 24 |
| singular | 0 | 0 | 0 |
| max steps | 3 | 0 | 0 |

Converged random rows moved by a median of 5e-4 (relative), at most 6e-2; 309
moved more than 1e-3. No row has a huge or non-finite float64 gradient.

A converged point is a numerical zero, not yet a proof (milestone 3 supplies
that). A failed row is not a proof that none exists.

`verifier/least_squares.py` follows up the failed rows with a damped
least-squares search (50 digits, 400 iterations) and labels each `stationary`
(`|F|` stationary but not zero), `runaway` (some coordinate beyond 1e5),
`creeping` or `zero found`. Five of the six failed random rows are stationary.

Choices made here (assumptions):

- "Diverged": one step longer than `1e3 * max(1, |x_stored_i|)` in some
  coordinate.
- "Singular": mpmath's LU reports a numerically singular matrix.
- "Left region": the run ends at the first step that would make `taui`, `Z1i`
  or `Z2i` non-positive; no damping.
- Gradient "huge": some `|dV/dx_i| > 0.1`, the scan's acceptance threshold.
- A row in both groups (21740) is run once and listed in each.
- `G` depends on the choice of duality frame; `V` does not.

## Milestone 3: Krawczyk proofs

For a box `X`, a point `c` in it and any matrix `Y`,
`K(X) = c - Y F(c) + (I - Y J(X)) (X - c)` contains every zero in `X`. So
`K(X)` inside the interior of `X` proves exactly one zero, and `K(X)` disjoint
from `X` proves none (`verifier/krawczyk.py`).

**Existence** (`m3_krawczyk.py`): all 1,351 zeros (1,350 from Newton, 1 from
least squares) are proved at the smallest radius, `1e-30`, with 200 bits. Seven
violate `Z1i >= 1` or `Z2i >= 1`. All others satisfy `taui > 0`, `Z1i >= 1`,
`Z2i >= 1` and a positive definite metric on the whole box.

**Final verdicts at delta = 1e-2** (`m3_report.py`, full tables in
`results/m3_report.txt`, per row in `results/m3_verdicts.csv`):

| verdict | random | random 95% Wilson | suspect | suspect_G |
|---|---|---|---|---|
| proved, within delta | 959 | 94.49% - 96.96% | 3 | 230 |
| proved, moved | 30 | 2.11% - 4.25% | 16 | 130 |
| out of region | 5 | 0.21% - 1.17% | 0 | 2 |
| ruled out within delta | 0 | 0.00% - 0.38% | 0 | 0 |
| runaway | 1 | 0.02% - 0.56% | 38 | 156 |
| undecided | 5 | 0.21% - 1.17% | 21 | 24 |

What the verdicts do not say: "proved, moved" does not exclude a second zero
within delta of the stored point, and "runaway" is a label from a local search,
not a proof.

**Exclusion** (`m3_exclusion.py`), for the 7 rows where least squares settles at
`|F| > 0`: at the depth limit of 12 all 7 are ruled out within `1e-3` and
undecided within `1e-2` (78% to 94% of the box excluded). A supplementary run
to depth 28 rules all 7 out within `1e-2` (at most 31,000 boxes); those results
are not used in the verdicts. Within `1e-1` they stay undecided at either depth.

Choices made here (assumptions):

- "Ball widths exceed r/10": the diameter of some component of `K(X)`, relative
  to `max(1, |c_k|)`.
- A side condition that the box does not decide counts as failed ("not
  decided"). None occurred.
- Positive definiteness is checked on the inverse metric (the `KZZb` file),
  which is equivalent.
- The distance to the stored point is
  `max_k |zero_k - stored_k| / max(1, |stored_k|)`, as in milestone 2.
- `suspect_G` is `F2 > 1` or `G > 1` (542 rows). `G > 1` alone is 523.
- The exclusion test also uses the mean value form `F(c) + J(X)(X - c)` as an
  enclosure of `F`, and bisects the coordinate that contributes most to it.
- Row 21705: Newton failed from the stored point but least squares reached a
  zero, so it was polished from there and proved like the others.
- Exclusion verdicts exist only for the least-squares "stationary" rows;
  "creeping" rows are undecided without an attempt.
- The 2D toy in the tests is `x^2 + y^2 = 4`, `x = y`; the lesson's own 2D
  system was not available.
- Tamper control: with one flux changed by +1, the old zero is not proved, and
  nothing Newton finds from the stored point is proved within 1e-2 of it.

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
