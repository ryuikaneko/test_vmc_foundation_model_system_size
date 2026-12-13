# Foundation model-selection correction notes — 2026-12-12

This snapshot supersedes the earlier automatic-model-selection implementation.

## What was wrong

The earlier selector always required the constant basis `1`.  Consequently it
could compare `1 + log(L)/L` against `1`, but it could not select a physically
important pure law such as

- `m_xy(L) = a log(L)/L`, or
- `gJ(L) = a/L`.

A second, subtler issue affected sparse parameter-wise masks combined with a
shared orthonormal basis transform: the transform could mix an active
nonconstant coordinate with a frozen constant coordinate.  A nominally pure
law could therefore contain a hidden constant contribution in the internal SR
coordinates.

## What is fixed

1. `global-subsets` now enumerates every nonempty subset of the declared basis
   library.  The four-function primary library therefore gives 15 candidates.
2. Parameter-wise search now uses add / drop / swap support moves.  A swap can
   replace a constant by pure `invL`, `logL_over_L`, etc.
3. Basis preconditioning is fitted independently inside each parameter's active
   support.  Frozen/absent raw coefficients cannot be reintroduced by the
   transform.
4. Pure nonconstant basis sets can be orthonormalized without centering; this
   preserves their function span.
5. Blind initial values and warm starts are projected by least squares onto the
   candidate support on the training sizes, making constant-to-pure comparisons
   fair.
6. The constant-preferring rule is retained only as a statistical tie-break.
   A pure decaying law wins whenever validation resolves a real improvement.

## Verification

- `pytest -q`: 27 passed.
- Pure `invL` foundation optimizer smoke tests: chain, square, triangular PASS.
- Mixed parameter support with orthonormal preconditioning: PASS.
- One-step parameter-wise search generated and optimized constant-to-pure
  `invL` swap candidates: PASS.

See `MODEL_SELECTION.md` and `RUNNING.md` for the corrected protocol.

## Adaptive SR stability controls

The canonical optimizers now optionally support adaptive BdG finite-difference steps and a trust radius in
physical parameter space.  See `ADAPTIVE_SR_NOTES.md`.  Legacy fixed-`hrel` behavior remains the default.
