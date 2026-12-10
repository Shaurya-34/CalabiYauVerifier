# Experiment 1: pre-registration

Written 2026-12-10, on top of commit `5d6a056`, before any run of this
experiment. This file is not edited after Stage 2 starts. Later changes go in
`results/exp1/report.txt`, each one listed and justified.

Items marked **[assumption]** are choices the request did not fix. Items marked
**[decided]** were put to the author and answered before this file was written.

## Question

Does a stronger optimiser produce more false passes under the V test than under
an F-term test?

## 1. Flux sampling

- Set: all integer `(m1, m2, m3, n1, n2, n3)` with `0 <= m1, n1 <= 16`, the
  other four in `[-16, 16]`, and sum of squares `<= 276`. This is the rule of
  `valid_m1n1_pairs` and `flux_iter_for_fixed_m1n1` in the scan's
  `gradient_P.py`: 30,770,178 tuples, the all-zero tuple included.
- Draw: uniform, by rejection from the box, `numpy.random.default_rng(10)`.
  No selection on anything the dataset says about a tuple. Repeats are kept.
- Stage 2 uses the first 2,000 tuples of this stream; Stage 3 uses the first N.

## 2. Objectives

- `|V|` as the scan: absolute value of V, `1e200` if not finite. Gradient: real
  part of the symbolic derivative of V, all zeros if any component is not finite.
- `|F|^2`: unweighted sum of squares of the real and imaginary parts of
  `D_tau W, D_Z1 W, D_Z2 W`. Gradient `2 J^T F`, with the same two guards.
- **[assumption]** pi and zeta(3) are exact here; the scan rounds them.

## 3. Arms

Four optimiser arms: {SLSQP, CMA-ES} x {V, F}, and a non-optimising baseline.

**[assumption]** Each test is paired with its own objective. The V arm minimises
`|V|` and is judged by the V test; the F arm minimises `|F|^2` and is judged by
the F test. A "(test, optimiser)" curve is one such arm.

### SLSQP

SciPy 1.17.1, as the scan sets it up (`utils/optimization_worker.py`):
`method="SLSQP"`, analytic gradient, inequality constraints
`x[k] - 1e-5 >= 0` for the three imaginary parts, `tol=1e-5`, default
iteration limit. The gradient is passed as a contiguous array (the Task 3 fix).
Start points: real parts uniform in `[-2, 2]`, imaginary parts in `[0.1, 2]`.

### CMA-ES

`cma` 4.6.0, default population (9 in six dimensions) and default stopping
rules. One run per flux choice, no restarts.
**[decided]** No box: the only bounds are imaginary parts `>= 1e-5`, as for
SLSQP. (A box at the start ranges contains none of the dataset's 76 loophole
rows.)
**[assumption]** Initial mean: the flux choice's first SLSQP start point.
Initial standard deviations: 1 for real parts, 0.5 for imaginary parts.

## 4. Optimiser strength

Total objective evaluations per flux choice: **S = 1e2, 1e3, 1e4, 1e5**.
Stage 3 may drop 1e5 if too slow; that is decided and written to
`experiments/exp1/STAGE3_DECISION.md` before Stage 3 runs.

- An evaluation is one call of the objective or one call of its gradient. The two
  are counted separately; the primary count is their sum. Constraint calls are
  not counted.
- SLSQP: `S / 100` restarts, each capped at 100 evaluations. A run that reaches
  the cap is stopped, and its endpoint is the lowest-objective point it
  evaluated that satisfies the bounds; otherwise the endpoint is SciPy's `x`.
  **[assumption]** Budget left unused by short runs is not given to others.
- CMA-ES: exactly one run with at most S evaluations (the last generation is cut
  short if needed). Endpoint: the best point evaluated.
- **[assumption]** Strength levels are nested: S = 1e3 consists of the first 10
  restarts of S = 1e5, and the CMA-ES endpoint at S is the best point among the
  first S evaluations of one run.
- **[assumption]** Seeds: start points `default_rng([13, flux index])`, shared by
  the V and F arms; CMA-ES `[14, flux index]`; baseline `[15, flux index]`.
- Secondary: wall-clock time and both evaluation counts, per arm.

## 5. Acceptance tests

Both tests require `Im tau > 0`, `Z1i >= 1`, `Z2i >= 1`, and finite values.

- V test: `V < t` for t in {1e-3, 1e-4, 10^-4.5, 1e-5, 1e-6}.
- F test: `|F|^2 < tau(S, t)`. For each strength level S, pool the endpoints at
  S of all four optimiser arms (the baseline is not pooled). If k of them pass
  the V test at t, `tau(S, t)` is the threshold under which exactly k of them
  pass on `|F|^2` (midway between the k-th and the next smallest value).
- **[assumption]** The thresholds are computed once on the whole sample and held
  fixed in the bootstrap.
- Solver success and the scan's gradient limit are not part of either test. No
  duplicate removal: every endpoint counts.

## 6. Ground truth

An accepted endpoint is a **false pass** if there is no proved root within
`D_K <= 1e-3` of it (headline). Sensitivity: relative coordinate distance
`max |dx| / max(1, |x|) <= 1e-2`.

- Every accepted endpoint (at any threshold) gets 50-digit Newton on `F = 0`
  with the milestone 2 settings. Newton's verdict is "true" if it converges to a
  root with `Im tau > 0`, `Im Z >= 1`, a positive definite Z metric, within the
  distance rule; otherwise "false". All rates use this verdict.
- Proof sample, seed 11: up to 200 endpoints per arm among those accepted at
  10^-4.5, stratified equally over (strength level) x (Newton verdict); a short
  stratum is taken whole and the rest filled at random from the others. Each goes
  through the full ladder (`verifier/ladder.py`: Krawczyk existence; where
  Newton fails, least squares and exclusion).
- Report the share of sampled endpoints where Newton's verdict and the proof
  agree, and separately the number the proofs leave undecided or runaway.

## 7. Loophole endpoint

An accepted endpoint with `e^K < 7.312835751982189e-4` (the 10th percentile of
`e^K` over the dataset's 127,241 SUSY rows) and `|F|^2 > 1`.

## 8. Baseline

For each flux choice, S random points, one evaluation each (nested over S).
Real parts uniform in `[-2, 2]`; `Z1i, Z2i` log-uniform in `[1, 1e6]`;
`Im tau` log-uniform in `[1e-3, 1e4]`. Each point is an endpoint, accepted by the
same tests with the same thresholds. Only accepted points are stored.

## 9. Primary analysis

- False-pass rate of an arm at S = false passes / accepted endpoints, pooled over
  flux choices.
- Plot it against `log10(S)` per (test, optimiser), with 95% intervals from a
  bootstrap over flux choices (2,000 resamples, seed 12, percentile intervals).
- Slope: ordinary least squares of the rate on `log10(S)` over the strength
  levels with at least one accepted endpoint. A resample with fewer than two such
  levels is dropped and counted.
- **Primary statistic: slope(V test) minus slope(F test) at matched pass rate,
  threshold 10^-4.5**, with its bootstrap interval, both arms resampled together.
- **[decided]** It is computed on SLSQP, the scan's optimiser. The same
  statistic on CMA-ES is a secondary replication.

## 10. Predictions (two-sided)

A curve "rises" if its slope's 95% interval is above 0, "falls" if below, and is
"flat" if it includes 0.

- (a) The V-test curve rises and the F-test curve is flat: supports "optimisers
  game the V test".
- (b) Both flat or both falling: the V test is not specially gameable.
- (c) Anything else: reported as observed.

All three are results.

## 11. Kill criterion

If the 95% interval of the primary statistic includes 0 (or lies below 0), the
claim "stronger optimisers exploit the V test" is not supported. The write-up
then leads with the audit and deduplication findings.

## 12. Secondary metric

Distinct true solutions per 1,000 evaluations, per arm and S: within each flux
choice, take the Newton roots of the true passes at 10^-4.5, group them so that
distinct means `D_K > 1e-3`, sum over flux choices, divide by evaluations used
/ 1000.

## Stage 2 (power check) definitions

2,000 flux choices, the scan's own setup: SLSQP on `|V|`, 10 starts, no cap.

- Scan-accepted: solver success, every gradient component `<= 0.1`, duplicates
  within a flux dropped after rounding to 2 significant digits.
- Accepted SUSY endpoint: scan-accepted, `Im tau > 0`, `Im Z >= 1`,
  `V < 10^-4.5`.
- Loophole endpoint: an accepted SUSY endpoint meeting section 7.
- Screen-flagged: an accepted SUSY endpoint that the Task 2 one-step Newton
  screen flags (a step above 1e-2 relative, or landing at `Im Z < 1`).
- Sizing: N such that the expected number of flux choices with a loophole
  endpoint is at least 30. If N > 20,000 or the total time exceeds 48 hours with
  8 workers, a reduced design is proposed.

## Known before registration

From the existing dataset (no new runs): 82,224 of the 30,770,178 flux tuples
(0.27%) have a SUSY row, and 64 (0.0002%) have a loophole row.
