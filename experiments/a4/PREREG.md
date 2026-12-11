# A4: what the scan misses. Pre-registration

Written 2026-12-11, on top of commit `2deede1`, before any A4 run. This file is
not edited after Stage 3 starts. Later changes go in `results/a4/report.txt`,
each one listed and justified. Items marked **[assumption]** are choices the
request did not fix.

## Question

For flux choices the scan actually tried, what fraction of proved SUSY vacua
(inside the scan's own search region and filters) are absent from the published
list?

## 1. Flux sample

100 flux tuples drawn without replacement, `numpy.random.default_rng(30)`, from
the distinct `(m1, m2, m3, n1, n2, n3)` that appear anywhere in the dataset (SUSY
or not), listed in lexicographic order. The scan certainly tried each of them.

## 2. The scan's region and filters

Copied from `utils/optimization_worker.py` and Section 4.1 of arXiv 2610.30273:

- starts: real parts uniform in `[-2, 2]`, imaginary parts in `[0.1, 2]`;
- optimiser constraint: imaginary parts `>= 1e-5`;
- accepted if the solver succeeds and every `|dV/dx| <= 0.1`;
- within a flux, duplicates dropped after rounding to 2 significant digits;
- LCS cut `Im Z1, Im Z2 >= 1`;
- Hessian cut: with `H` the Hessian of V and `delta = 1e-10 + 1e-5 max|eig H|`,
  excluded if the smallest eigenvalue is below `-delta`;
- one solution kept per group within `D_K <= 1e-3` in a Z4 flux orbit;
- SUSY label: `V < 10^-4.5`.

**A vacuum counts** if `Im tau >= 1e-5`, `Z1i >= 1`, `Z2i >= 1` and the Z metric
is positive definite. **[assumption]** The filters, not the start box, define the
region: they do not restrict real parts or large imaginary parts, and the
published list has many rows outside the start box. Reported beside it: the same
numbers for vacua inside the start box only (`|Re| <= 2`, `Im tau` in `[0.1, 2]`,
`Im Z` in `[1, 2]`).

## 3. Finding roots

- 2,000 starts per flux, uniform in the start region,
  `default_rng([31, flux index])`.
- 50-digit Newton on `F_susy = 0` with the milestone 2 settings
  (`verifier/newton.py`: undamped, `|F| < 1e-40`, 50 steps).
- Two results are the same root if every coordinate agrees to within
  `1e-20 * max(1, |x|)`.
- Every distinct root is put through the milestone 3 Krawczyk proof (existence
  and uniqueness box) and the side conditions on the whole box.
- A **proved vacuum** has both. Roots that fail the side conditions are outside
  the region. Roots without a proof (for example on a flat direction) are
  reported and not counted.

## 4. Symmetry

The paper's Z4 (Eqs. 20-22), as implemented in Task 5:
`(m, n) -> (-n, m)` or `(n, -m)` with `tau -> -1/tau`, and `(m, n) -> (-m, -n)`
with `tau` unchanged. The moduli Z do not change. Each vacuum is brought to its
orbit's representative frame (`verifier/dedup.py`); roots that coincide there
count once.

**Amended 2026-12-11, in Stage 2, before any pilot data.** The first version
(commit `3f3f278`) also used the rest of SL(2,Z), adding `tau -> tau + 1` after a
numerical check. The check failed: V changes, and no linear map of the six
fluxes restores `D_iW` (best least-squares relative residual 0.066 over 40 random
points). The six-flux family is closed under Z4 only.

## 5. Matching against the published list

The SUSY rows are polished as in Task 5 (`results/task5_polish.parquet`; rows
that did not converge keep their stored point). A proved vacuum is **listed** if
a polished SUSY row **with the same flux** lies within `D_K <= 1e-3` of it
(sensitivity: `1e-2`). Otherwise it is an **apparent miss**.

## 6. Rule-outs, applied to every apparent miss in this order

1. **Symmetry image:** a polished SUSY row with an image flux lies within
   `D_K <= 1e-3` after mapping. Not a miss.
2. **Filter:** the vacuum fails the Hessian cut (a proved vacuum has `V = 0` and
   zero gradient, so the other filters pass by construction; whether it lies in
   the start box is recorded). Not a miss.
3. **Ambiguous [assumption]:** some row of any image flux comes close without
   matching: a SUSY row with `1e-3 < D_K <= 1e-2`, a non-SUSY row within `1e-2`,
   or an unpolished SUSY row within `0.1`.
4. Otherwise a **missed vacuum**.

## 7. Outcomes

- **Missed fraction = missed vacua (after the rule-outs) / proved vacua.**
  95% Wilson interval, and a bootstrap interval over the 100 flux choices (2,000
  resamples, seed 32, percentile).
- Also: the apparent-miss fraction, the fraction with matching at `1e-2`, the
  per-flux distribution of misses, and the rule-out table.
- Check on the search itself: the share of the published vacua at these fluxes
  (merged as in Task 5) that the 2,000 starts find.

## 8. Saturation

For each flux, count the proved vacua first found by starts 1,501 to 2,000.
**[assumption]** If they are more than 5% of all proved vacua, the counts of
vacua and of misses are lower bounds and are stated as such.

## 9. Kill criterion (decide by 2026-12-14)

Stop A4 if

- the missed fraction is under 10% after the rule-outs, or
- most apparent misses cannot be cleanly separated from symmetry or filter
  artefacts. **[assumption]** "Cannot be separated" means category 3 holds more
  than half of the apparent misses.

## 10. Net count

On the 100 flux choices, per flux and in total: published SUSY rows; distinct
published vacua after Task 5's merging; missed vacua; and distinct published
plus missed.

## Stage 2 checks (feasibility only)

- **A:** whether `F_susy = 0` (no instanton terms) is a polynomial system after
  clearing denominators; degrees and number of variables.
- **B:** the 5 random-group rows ruled out in milestone 3, on the same moduli box
  (relative radius 1e-2, depth 28). One flux component per row, chosen with
  `default_rng(33)`, is widened to `value +- 1`, `+- 2`, `+- 4` and the exclusion
  proof is rerun with that interval. **[assumption]** At most 1,000,000 boxes
  per run.
