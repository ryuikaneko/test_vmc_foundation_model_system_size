# Paper-clean canonical protocol

Version: `paper-clean-v1`  
Date frozen: 2026-12-13

This document is the canonical experimental protocol for paper-facing
chain/square/triangular comparisons.  It changes **no Python physics or
optimization code** relative to the adaptive canonical package from which this
archive was made.  It only separates blind benchmark initialization from
historical reproduction seeds and makes the train/validation/test and
model-selection rules explicit.

## 1. Common scientific objective

For training sizes `T`, the shared size-law coefficients are optimized against

\[
\mathcal L_{\rm train}=\frac{1}{|T|}\sum_{L\in T}\frac{E_L}{N_L}.
\]

Every size therefore receives equal weight after conversion to energy density.
The shared SR system is formed from per-size objects

\[
S=|T|^{-1}\sum_L S_L,\qquad g=|T|^{-1}\sum_L g_L,
\]

and one common coefficient update is solved.  Per-size `S_L` and `g_L` remain
independent diagnostics and may point in different directions.

No structure factor, magnetization, V-score, or test observable enters the
training objective or automatic model-selection score.  Those observables are
reported only after a model has been frozen.

## 2. Blind initialization policy

Historical optimized seeds are forbidden in the primary benchmark.  They are
kept only in `references/historical_reproduction_seeds.csv`.

### Chain

Use the fixed weak-AF blind seed

```text
(m_xy, delta3, gJ) = (0.01, 0.01, -0.01)
```

for every training size.  The weak AF seed is a predeclared physical prior for
the one-dimensional critical model, not a finite-size fit.

### Ordered 2D models: square and triangular

Use the same AF-amplitude prescreen rule for both models:

```text
m_AF in {0.5, 1.0, 1.5}
```

with all non-AF parameters fixed at small `O(10^-2)` values:

```text
square:     (m_xy, delta_d, gJ) = (m_AF, +0.01, -0.01)
triangular: (m120, d1, d2, gJ, beta_HE)
            = (m_AF, +0.01, -0.01, -0.01, +0.01)
```

The triangular opposite signs of `d1,d2` only avoid the special exactly
symmetric `d1=d2=0` point.  They are not fitted pairing information.

Prescreen procedure:

1. Evaluate the **raw, unoptimized** candidate states on training sizes only.
2. Give every AF candidate identical MC seeds and sampling budget.
3. Rank by the equal-size mean energy density only.
4. Define a one-combined-SEM tie band around the numerical best.
5. If `m_AF=1.0` is tied, choose `1.0`; otherwise choose the tied candidate
   closest to `1.0`, then the smaller AF amplitude if still tied.
6. Do not inspect validation/test sizes or observables during this step.

The machine-readable candidates are in
`references/paper_benchmark_seed_candidates.csv`.

## 3. Constant-law burn-in

After seed selection, first optimize a constant shared model on the training
sizes.  This burn-in is part of training and must not inspect test data.

A burn-in is considered mature only after both conditions hold over a recorded
window:

- validation/checkpoint energy no longer shows a systematic downward drift
  larger than its MC uncertainty;
- physical parameters no longer show a monotonic drift larger than the typical
  accepted SR step.

The iteration count itself is not a cross-model fairness target: models have
different parameter counts and conditioning.  What is held fixed across
candidate models **within a selection stage** is the additional SR budget,
MC budget, and random-seed rule.

Training-only coordinate scans are not part of the primary paper-clean
protocol.  If used as a robustness study, they must be labeled separately and
must be applied according to a preregistered rule rather than only to one model.

## 4. Foundation size-law hypothesis class

Primary basis library:

```text
1, invL, logL_over_L, invL2
```

The constant basis is available but is **not mandatory**.  Pure laws such as
`a/L` and `a log(L)/L` are valid candidates.

`invLogL` is excluded from the primary analysis.  It may be used only in a
separately labeled extended-library robustness test.

Primary search mode:

```text
parameter-wise-stepwise
```

with `basis-transform=orthonormal`.  Each accepted/current model is compared
with `stay` plus every one-edit add/drop/swap neighbor, all receiving the same
additional optimization budget.  The swap move is required so that a pure
decaying law is reachable directly from a constant law.

## 5. Validation and simplicity rule

Candidates are selected using **held-out validation energy density only**.
The primary selection band is one combined SEM (`selection_sigma=1`).

For every step:

1. Run a low/medium-stat equal-budget screen.
2. Form a finalist set containing the numerical best and every candidate that
   can affect the one-SEM simplicity decision.
3. Re-evaluate finalists with common validation seeds and a common high-stat
   budget.
4. Choose the simplest candidate within the one-SEM band of the numerical
   best.

Simplicity priority is the implementation's existing rule: fewer trainable
coefficients, fewer nonconstant coefficients, fewer parameters lacking a
constant term, then fewer distinct bases.  A constant wins only when the data
cannot resolve the more complex/nonconstant alternative.

## 6. Numerical stabilization

Adaptive finite differences and the trust radius are numerical safeguards, not
extra variational freedom.  The implementation is shared by all models.

For paper-facing runs, record in the run manifest:

- `hrel` or the ordered `adaptive_hrel_list`;
- accepted `selected_hrel` at every SR step;
- SR metric condition number;
- trust radius and actual `trust_scale`;
- skipped adaptive-FD updates, if any.

Triangular runs use adaptive finite differences because fixed steps were shown
on training sizes to cross highly sensitive Thouless/Pfaffian regions.  The
conditioning calibration was performed without validation/test observables.
A conservative starting ladder is

```text
3e-6,1e-6,3e-7,1e-7
```

with `adaptive_condition_max=1e6`, `adaptive_gradient_max=1.0`, and a small
physical trust radius (the conservative calibration used approximately
`0.002-0.0025`).

Chain and square may use the same adaptive machinery; if fixed finite
differences are retained because they already satisfy the numerical
conditioning criterion, that choice must be recorded before inspecting test
results.  No physical conclusion may depend on silently changing numerical
stabilization after test inspection.

## 7. Model-specific parameter content

The optimizer/sampler/model-selection code is shared.  Only the physics builder
is model-specific.

- Chain: `(m_xy, delta3, gJ)`; three parameters.
- Square: `(m_xy, delta_d, gJ)`; three parameters.
- Triangular: `(m120, d1, d2, gJ, beta_HE)`; five parameters with
  `lambda_DSL=1` fixed structurally.

`t1=1` is the fixed energy scale and is never optimized.

## 8. Data-split provenance

The following splits reproduce the formal exploratory analyses already carried
out in this project:

| model | training | validation | previously inspected test/diagnostic sizes |
|---|---|---|---|
| chain | `16,24,32` | `64` | `48,96,128` |
| square | `6,8,10` | `12` | `14,16,18` |
| triangular | `4,6,8` | `12` | `10,14` |

These sizes are listed for provenance.  Because several were already inspected
during method development, they must **not** be described as pristine unseen
tests in a new confirmatory paper rerun.

For a genuinely new blind confirmatory test, choose and record fresh test sizes
*before* running the paper-clean benchmark.  The package intentionally does not
silently relabel previously viewed sizes as unseen.

## 9. What historical seeds are allowed to do

`references/historical_reproduction_seeds.csv` may be used for exactly two
purposes:

1. reproduce an older result;
2. provide a post-freeze external benchmark after the blind model has already
   been selected.

They may not be used to initialize the primary blind benchmark, choose a basis,
choose a validation horizon, or tune numerical hyperparameters.

## 10. Minimum run manifest

Every paper-facing run should save:

- archive/git hash;
- model and exact parameter order;
- seed-policy ID and selected seed candidate;
- train/validation/test sizes and whether each had been inspected previously;
- basis library and selection mode;
- all SR/MC budgets and RNG seeds;
- adaptive-FD/trust settings;
- selected raw size-law coefficients;
- final high-stat validation table;
- post-freeze test observables.

A machine-readable protocol template is provided in
`protocols/paper_benchmark_v1.json`.
