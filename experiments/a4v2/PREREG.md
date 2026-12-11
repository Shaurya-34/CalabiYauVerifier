# A4 version 2: vacua at fluxes where the scan published nothing. Pre-registration

Written 2026-12-11, on top of commit `1e39bc6`, before any v2 data. This file is
not edited after Stage 2 starts. Later changes go in `results/a4v2/report.txt`,
each one listed and justified. Items marked **[assumption]** are choices the
request did not fix.

Version 1 (`experiments/a4`) is frozen. Its verdict is "inconclusive
(underpowered: 0 of 6, Wilson 0-39%)".

## Question

Do SUSY vacua exist at flux choices where the scan published nothing, and how
many SUSY vacua is the published list missing in total?

## 1. Flux sample

**N = 50,000** tuples drawn uniformly, without replacement, from the scan's full
enumeration (`gradient_P.py`): `0 <= m1, n1 <= 16`, `m2, m3, n2, n3` in
`[-16, 16]`, sum of the six squares `<= 276`; 30,770,178 tuples, the all-zero one
included. Drawn by rejection from the surrounding box with
`numpy.random.default_rng(40)`, keeping the first occurrence of each tuple.

The request said N = 10,000. It was raised before pre-registration, by the
requester's choice, because with 10,000 even zero misses gives a 95% upper bound
of 15% of 79,789, so the verdict in section 7 could not be reached. At 50,000 the
bound is 3.0% with no miss, 4.4% with one and 5.6% with two.

Recorded: how many sampled tuples have at least one published SUSY row, under the
tuple itself and under its Z4 orbit.

## 2. Search, proofs and matching: as in version 1

- 300 starts per flux, uniform in the scan's start region (real parts in
  `[-2, 2]`, imaginary parts in `[0.1, 2]`), `default_rng([41, flux index])`.
  Justification: version 1 found every vacuum within 165 starts.
- 50-digit Newton (`verifier/newton.py`), roots merged at `1e-20`, Krawczyk
  proof, side conditions `Im tau >= 1e-5`, `Im Z >= 1`, Z metric positive
  definite.
- Z4 reduction among the roots of a flux; matching at `D_K <= 1e-3` against the
  published rows of the flux's Z4 orbit, SUSY rows polished as in Task 5
  (sensitivity: `1e-2`).
- Rule-outs in version 1's order. A proved vacuum not listed under its own flux
  is: a **symmetry image** of a listed row; else failing the **Hessian cut**;
  else **ambiguous** (a SUSY row at `1e-3 < D_K <= 1e-2`, a non-SUSY row within
  `1e-2`, or an unpolished SUSY row within `0.1`); else **missed**.

Roots without a proof are counted and reported, never counted as vacua.

## 3. Empty flux

**[assumption]** A flux is **empty** if no published SUSY row exists anywhere in
its Z4 orbit. The published list keeps one representative per orbit, so a row
under an image flux counts.

## 4. Outcomes

- **(a) Missed at empty fluxes:** proved vacua at empty fluxes classed *missed*,
  as a count and as a fraction of all proved vacua, with a 95% Wilson interval.
  Beside it: the ambiguous ones at empty fluxes.
- **(b) Missed at fluxes with published rows:** missed vacua / proved vacua at
  non-empty fluxes, with a 95% Wilson interval.
- **(c) Implied dataset-wide number of missed SUSY vacua**, (a) and (b) together.
- **(d) Net count:** published 127,241 -> deduplicated (Task 5) 79,789 ->
  79,789 plus (c), with (c)'s interval.

## 5. Scaling (outcome c)

**[assumption]** 79,789 counts vacua once per Z4 orbit, so the estimate does too.
A sampled tuple gets weight `w = 1 / (number of enumerated tuples in its orbit)`:
1 if `m1, n1 > 0`, 1/2 if one of them is 0, 1/4 if both are (1 for the all-zero
tuple). Then

    estimate = 30,770,178 / N * sum over sampled fluxes of w * (missed vacua)

95% interval **[assumption]**: the Wilson interval for the fraction of sampled
fluxes with at least one missed vacuum, times the mean weighted number of misses
per such flux (1 if there are none), times 30,770,178.

Reported beside it: the unweighted figure (per tuple), and the same estimate with
the ambiguous vacua counted as misses.

Calibration: the same weighted scaling applied to the published vacua at the
sampled fluxes should come out near 79,789.

## 6. Saturation and the search's own recall

- Every vacuum's first start index is recorded; the distribution is reported.
- **[assumption]** The result is a **lower bound** if more than 5% of proved
  vacua are first found by starts 226 to 300, or if the search finds less than
  95% of the published vacua at the sampled fluxes (published vacua that are
  polished and inside the region).

## 7. Verdict

- If the 95% upper bound of (c) is below 5% of 79,789 (that is, below 3,989):
  "the scan's recall is high; misses don't change the count materially".
- Otherwise: report the corrected net count.

Both are results. **[assumption]** If section 6 flags a lower bound, the first
verdict is not claimed. If counting the ambiguous vacua as misses would change
the verdict, the report says so next to it.
