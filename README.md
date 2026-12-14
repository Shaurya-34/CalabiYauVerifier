# Flux vacua verifier

Audits the Type IIB flux vacua dataset published at
<https://github.com/Hamada-Yuta/FluxVacuaSearch> (Hamada, Uematsu and Yamazaki,
[arXiv:2610.30273](https://arxiv.org/abs/2610.30273)). This is an independent
check, not affiliated with the authors.

## Results

The dataset has 1,296,633 solutions, of which 127,241 meet the paper's numerical
supersymmetry (SUSY) criterion `V < 10^-4.5`.

**Many SUSY rows are the same vacuum.**

| count | SUSY vacua |
|---|---|
| published | 127,241 |
| the paper's duplicate rule, rebuilt, on the stored points | 110,259 |
| the same rule after polishing every point | 79,789 |
| plus the estimated missed vacua | 83,789 (95% interval 81,727 to 88,046) |

- Net overcount of the published figure: 34.1% (30.6% to 35.8%). It is at most
  this, because the missed count is a lower bound. If only the merges the paper's
  own rule would make are counted, it is 20.8%.
- 79,789 comes from float64 polishing and the paper's distance cutoff
  (`D_K <= 1e-3`). The vacua in it are **not** all proved one by one. Sampled
  merges were: 1,387 of 1,387 after polishing and 200 of 200 extra merges on the
  stored points are one root (Krawczyk).

**Some vacua are missing.** On 50,000 random flux choices, 7 of 147 proved SUSY
vacua are not in the published SUSY list, which implies about 4,000 missed
dataset-wide (95% interval 1,938 to 8,257).

**Most sampled rows are real, but often not exactly where stored.** 1,000 random
SUSY rows, judged with the paper's distance:

| verdict | rows |
|---|---|
| root proved within `D_K <= 1e-3` of the stored point | 759 |
| root proved, farther away | 230 |
| no root within that distance (proved) | 5 |
| root outside the scan's region | 5 |
| runaway (a numerical label, not a proof) | 1 |

A second implementation re-proved 20 verdicts (made with a 1% relative tolerance)
and agreed on all 20.

**Effect on the paper's analysis.**

- A one-Newton-step screen flags 2.6% of SUSY rows. 199 of 200 flagged rows are
  not confirmed, but it also misses a quarter of the rows it passes.
- Without the flagged rows, the largest `Im tau` in the paper's summary table
  drops from 1,720 to 179.
- Their classifier is about as good: 92.9% of its top 5% is SUSY with the
  original labels and 92.5% with screened labels (86.5% with a stricter screen).

**Limits.** One manifold and its two-modulus symmetric sector; no instanton
corrections, as in the scan. A proof here is about the model's equations. The
duplicate rule had to be rebuilt from the paper's text and does not reproduce it
exactly. Each number is detailed, with its assumptions, in the sections below
and in `results/`.

## Rerun everything (PowerShell, from the repository root)

The upstream repository is data only: the verifier never runs or imports its
scripts. The one exception is Task 4, which runs their classifier in its own
environment. It is not committed here. Results were produced from upstream commit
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
.venv\Scripts\python.exe -m verifier.check2.run
```

```powershell
.venv\Scripts\python.exe -m verifier.analysis.failure
```

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The four later tasks (sections below) have their own commands, and a plain
summary is in `results/summary_tasks1to4.txt`.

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
| ruled out within delta | 5 | 0.21% - 1.17% | 0 | 2 |
| runaway | 1 | 0.02% - 0.56% | 38 | 156 |
| undecided | 0 | 0.00% - 0.38% | 21 | 22 |

What the verdicts do not say: "proved, moved" does not exclude a second zero
within delta of the stored point, and "runaway" is a label from a local search,
not a proof.

**Exclusion** (`m3_exclusion.py`), for the 7 rows where least squares settles at
`|F| > 0`: all 7 are ruled out within `1e-3` and `1e-2` (at most 31,000 boxes),
and stay undecided within `1e-1`. Verdicts use bisection depth 28. The limit
first asked for was 12, which was too shallow at `1e-2` (78% to 94% of the box
excluded); the change was decided after seeing both results.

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
- Failure analysis choices: AUCs are oriented to be at least 0.5 on the full
  data and the bootstrap keeps that orientation; "best threshold" means best F1,
  plus the one that flags fewest rows at 80% recall, both chosen in-sample; the
  logistic regression has L2 weight 1 (0.5 * |w|^2 on the summed log-loss) and
  stratified folds; the conditioning check uses the 2-norm distance to the root,
  to match the 2-norm bound. `log10 V`, `log10 G` and `log10 e^K` are exactly
  linearly dependent, so the regression weights are not interpretable one by one.
- Row 21705: Newton failed from the stored point but least squares reached a
  zero, so it was polished from there and proved like the others.
- Exclusion verdicts exist only for the least-squares "stationary" rows;
  "creeping" rows are undecided without an attempt.
- The 2D toy in the tests is `x^2 + y^2 = 4`, `x = y`; the lesson's own 2D
  system was not available.
- Tamper control: with one flux changed by +1, the old zero is not proved, and
  nothing Newton finds from the stored point is proved within 1e-2 of it.

## Second implementation (`verifier/check2/`)

Re-proves 20 random-group verdicts with code that shares nothing with
`verifier/equations.py`, `verifier/model.py`, `verifier/krawczyk.py` or
python-flint: its own parser for the input files, its own differentiation and
code generation, mpmath endpoint intervals (`iv`; `pi` as `iv.pi`, `zeta(3)` as
a width-1e-60 interval around a 100-digit value), and its own Krawczyk and
bisection. It reads the 50-digit roots from `results/m2_newton.parquet` (data).
It takes the metric from `log(EK)` instead of the `KZZb` file. SymPy is told to
use pure-Python integers so that it does not use python-flint either.

`results/check2_rows.csv` lists the rows (8 "proved, within delta" and 2
"proved, moved" drawn with seed 2, all 5 "ruled out", all 5 "out of region");
`results/check2_verdicts.csv` puts both implementations side by side, and
`results/check2_timings.csv` has the times (kept apart so that the verdicts
reproduce byte for byte). All 20 verdicts agree, including the reasons for the
out-of-region rows and the distances to the stored points.

| check | count | median | longest |
|---|---|---|---|
| existence, radius 1e-30 | 15 | 0.07 s | 0.17 s |
| side conditions | 15 | 0.002 s | 0.003 s |
| exclusion, 1e-3 box | 5 | 0.05 s | 1.4 s |
| exclusion, 1e-2 box (depth 28) | 5 | 8 min | 27 min |

All five 1e-2 boxes were fully excluded, well inside the 2-hour budget. Box
counts differ from the first implementation (3,223 against 2,943 for row 997229,
40,929 against 30,643 for row 1289412) because the bisection rule is its own.

## Failure analysis (`verifier/analysis/failure.py`)

Random group; "not confirmed" is any verdict other than "proved, within delta"
at delta = 1e-2 (41 rows). Outputs: `results/failure_features.csv` (features
and verdicts per row), `results/failure_report.txt` (all tables) and
`results/failure_figure.png`. The numbers are in the report file.

## Distances in the paper's metric (Task 1)

`verifier/dk.py` implements `D_K` (arXiv 2610.30273, Eqs. 44-45; the equations
are quoted in the module). It is not a local approximation: the `tau` part is the
exact geodesic distance and the `Z` part is integrated along the straight line.
`verifier/task1_dk.py` redoes the verdicts with `D_K <= 1e-3` (headline, the
paper's duplicate threshold) and `1e-2`; the old rule (relative coordinates,
1e-2) stays as a sensitivity column. Results: `results/task1_summary.txt`,
`task1_verdicts.csv`, `task1_exclusion.parquet`, `dk_vs_rel.png`.

On the random 1,000 the confirmed count is 759 under `D_K <= 1e-3`, against 959
under the old rule.

```powershell
.venv\Scripts\python.exe -m verifier.task1_dk
```

"Ruled out" under `D_K` is a proof on a region that contains the whole `D_K`
ball (`dk.ball`), not on the old coordinate box.

Assumption: `K_{i jbar}` is the inverse of the `KZZb` file's matrix.

## A cheap screen on every row (Task 2)

```powershell
.venv\Scripts\python.exe -m verifier.task2_screen
```

One float64 Newton step at each stored point; a row is flagged if the step moves
a coordinate by more than 1e-2 (relative), lands below `Im Z = 1`, or is not
finite. 3,352 of the 127,241 SUSY rows are flagged (2.63%). 200 flagged and 200
unflagged rows then go through the full ladder (`verifier/ladder.py`).

| not confirmed | `D_K <= 1e-3` | relative 1e-2 (old) |
|---|---|---|
| flagged rows | 199 of 200 | 199 of 200 |
| unflagged rows | 50 of 200 | 0 of 200 |

So the screen is precise under both rules, but under `D_K <= 1e-3` it misses a
quarter of the rows it passes, all of them "proved, moved": its 1e-2 limit is
ten times looser than that rule. The `D_K` variant of the screen (column
`flagged_dk`, an addition) made no mistake on the 400 rows. Per-row results for
all SUSY rows: `results/screen_all.parquet`; tables: `results/task2_summary.txt`.

## Two objectives (Task 3)

```powershell
.venv\Scripts\python.exe -m verifier.task3_two_objectives
```

Does minimising `|V|` drive the optimiser into points where `V` is small only
because `e^K` is small? 50 flux tuples, the same 10 starts for each objective,
the scan's SLSQP settings; every SUSY-accepted endpoint goes through the ladder.

| | `abs(V)` (scan) | `abs(F_susy)^2` |
|---|---|---|
| SUSY-accepted endpoints | 141 | 53 |
| confirmed (`D_K <= 1e-3`) | 119 (84%) | 52 (98%) |
| loophole (`e^K` below p10, `abs(F)^2 > 1`) | 13 | 0 |

Yes: the `V` objective is not confirmed more often, by 14 points (95% bootstrap
over flux tuples: 4 to 26). All 13 loophole endpoints are on the 15 tuples chosen
because the scan had a loophole row there; without those tuples the gap is 6
points (0 to 15), which is not a clear difference. `V` also finds more than twice
as many confirmed zeros. Full table: `results/task3_summary.txt`.

Choices made here (assumptions):

- The 0.1 gradient limit is applied to each objective's own gradient. `|F|^2` is
  on a much larger scale than `V`, so the limit is stricter for it.
- A non-finite objective or gradient is never accepted (the scan's zero-gradient
  fallback can accept one; the paper's later selection removes them).
- The scan's duplicate rounding is applied; its Hessian test is not.
- "Confirmed row" tuples come from the random group, "loophole" tuples from the
  78 rows with `F2 > 1`; the `e^K` 10th percentile is over all 1,296,633 rows.
- SciPy 1.17's SLSQP ignores array strides, so the gradient passed to it must be
  contiguous. A first run had this wrong; there is a test for it now.

## Do the paper's own results change? (Task 4)

```powershell
uv venv --python 3.11 .venv-analysis
```

```powershell
uv pip install --python .venv-analysis\Scripts\python.exe -r ext\FluxVacuaSearch\requirements-analysis.txt
```

```powershell
.venv\Scripts\python.exe -m verifier.task4_labels
```

Their classifier reproduces at 47.32% (paper: 47.2%). Then every SUSY row that
the Task 2 screen flags loses its label (127,241 to 123,889), and the same
quantities are recomputed. **These results change**, by little in the bulk:

| quantity | original | corrected |
|---|---|---|
| SUSY rows recovered in the top 5% | 47.32% | 48.46% |
| share of the top 5% that is SUSY | 92.9% | 92.5% |
| overall SUSY fraction | 9.81% | 9.56% |
| largest `taui` / `Z1i` / `Z2i` (Table 3) | 1720 / 634 / 1590 | 179 / 24 / 47 |

The rise in recall comes from having fewer SUSY rows, not from a better
classifier. 15 of the 18 quartiles in Table 3, and 124 of 166 per-flux
fractions, move by more than one standard error. The extreme values in Table 3
all came from flagged rows, and the ladder confirms none of those rows (rows
31348 and 24755 run away; 26649 and 2910 are undecided). The proxy itself removes about 17 good rows. Under
`D_K <= 1e-3` it keeps about 31,000 rows that are not confirmed; under the old
1e-2 rule, none were found in the sample. Details: `results/task4_summary.txt`.

## How many distinct SUSY vacua? (Task 5)

```powershell
.venv\Scripts\python.exe -m verifier.task5_distinct
```

Every SUSY row is polished with float64 Newton on `F_susy` (at most 20 steps,
`|F| < 1e-12`; 126,504 of 127,241 converge), then the paper's duplicate rule is
applied: within each Z4 flux orbit, groups with every pair at `D_K <= 1e-3`.

| | distinct SUSY vacua |
|---|---|
| the paper's SUSY solutions | 127,241 |
| their rule applied again to the stored points | 110,259 |
| the same rule on the polished points | **79,789** |

The 737 unpolished rows keep their stored point. All 1,387 merged pairs that
involve one of the 1,000 random rows are proved to be the same root. Their
repository has no code for this step, so `verifier/dedup.py` rebuilds it from
Section 4.1; the representative flux, the common frame for `tau` and the greedy
grouping order are assumptions. The rebuild is **not exact**: on the stored
points it still merges 19,906 of 1,296,633 rows. The pair count jumps exactly at
1e-3, so the metric and limit match. The cause is not identified: a post-hoc
check (below) finds that grouping order does not explain it. Details:
`results/task5_summary.txt`.

Post-hoc check of that gap on the SUSY rows (not pre-registered), in
`results/a4v2/dedup_gap.txt`:

```powershell
.venv\Scripts\python.exe -m experiments.a4v2.dedup_gap
```

- 200 of the 16,982 merges, polished and proved with Krawczyk: all 200 are one
  root (95% Wilson 98.1% to 100%).
- 88% of the merges join rows of one flux, and in 81% neither row has another
  neighbour within 1e-3.
- Net overcount of the published 127,241: 34.1% if these are duplicates, 20.8%
  if only the paper's rule counts.

## Experiment 1: do stronger optimisers game the V test?

Pre-registered in `experiments/exp1/PREREG.md`. Stages 1 (pre-registration) and
2 (power check) are done; the sweep has not been run.

```powershell
.venv\Scripts\python.exe -m experiments.exp1.pilot
```

On 2,000 uniformly drawn flux choices, 10 have an accepted SUSY endpoint and
none a loophole endpoint. Details, sizing and four problems found in the
registered design: `results/exp1/pilot_report.txt`.

## A4: what does the scan miss?

Pre-registered in `experiments/a4/PREREG.md`. On 100 flux choices from the
dataset, 2,000 Newton starts each, every root proved with Krawczyk.

```powershell
.venv\Scripts\python.exe -m experiments.a4.check_a
.venv\Scripts\python.exe -m experiments.a4.check_b       # about 2 hours
.venv\Scripts\python.exe -m experiments.a4.check_b_zero
.venv\Scripts\python.exe -m experiments.a4.pilot search  # about 5 minutes
.venv\Scripts\python.exe -m experiments.a4.pilot report
```

- 6 proved SUSY vacua in the scan's filter region; all 6 are in the published
  list, so 0 are missed.
- Verdict: inconclusive (underpowered: 0 of 6, Wilson 0-39%). Fluxes where the
  scan published nothing are not in the sample.
- Check A: without instanton terms `F_susy = 0` is a polynomial system (6
  equations, degrees 4, 4, 6, 6, 6, 6).
- Check B: giving one flux as an interval (+-1, 2, 4) excludes nothing. For one
  row a zero at a non-integer flux is proved, so no such proof can succeed there.

Details: `results/a4/report.txt`.

## A4 version 2: vacua where the scan published nothing

Pre-registered in `experiments/a4v2/PREREG.md`. 50,000 flux tuples, uniform
over the scan's 30,770,178, with 300 Newton starts each.

```powershell
.venv\Scripts\python.exe -m experiments.a4v2.run search  # about 10 hours, resumable
.venv\Scripts\python.exe -m experiments.a4v2.run report
```

- 147 proved SUSY vacua; 7 are missed, 5 of them at fluxes with no published
  SUSY row.
- Implied misses dataset-wide: 4,000 (95% interval 1,938 to 8,257). Net count
  83,789.
- Lower bound: the search found only 88.6% of the published vacua at these
  fluxes.

Details: `results/a4v2/report.txt`.

Post-hoc checks (not pre-registered), in `results/a4v2/posthoc.txt`:

```powershell
.venv\Scripts\python.exe -m experiments.a4v2.posthoc
```

- All 7 misses survive the rechecks. For 3, the scan published a row above the
  `V` cut from which Newton reaches the vacuum.
- Capture-recapture (likely an underestimate): 4,511 missed vacua.
- Net overcount `1 - 83,789 / 110,259` = 24.0% (20.1% to 25.9%), an upper bound.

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
