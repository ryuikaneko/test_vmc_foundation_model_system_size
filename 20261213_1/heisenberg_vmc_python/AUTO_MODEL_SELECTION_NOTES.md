# Automatic model-selection implementation notes

> Paper-clean note: the primary paper protocol is frozen in `PAPER_PROTOCOL.md`; this file documents implementation details and historical development context.


Current corrected implementation (2026-12-12).

## Shared implementation

- `common/model_selection.py`
  - core library: `1, invL, logL_over_L, invL2`
  - optional `invLogL`
  - exhaustive nonempty global subsets, including pure nonconstant laws
  - parameter-wise add/drop/swap stepwise neighborhood
  - least-squares projection of blind/source laws into candidate supports
  - equal-size validation energy + propagated SEM
  - simplicity / constant-preferring tie-break
- `common/size_law.py`
  - raw named bases
  - shared and per-parameter support-preserving transforms
  - orthonormalization of pure nonconstant basis sets without introducing a
    hidden constant
- `common/foundation_sr.py`
  - shared multi-size SR and diagnostics
  - chain rule supports parameter-dependent transformed basis features
- `scripts/select_foundation_model.py`
  - CLI/orchestration only
  - `global-subsets`
  - corrected `parameter-wise-stepwise`
  - historical `parameter-wise-forward` alias

## Important correction

An earlier selector required every candidate to contain the constant basis.
That was unfair for chain-like asymptotic laws such as pure `log(L)/L` or pure
`1/L`.  The restriction has been removed.

A second subtle issue was fixed at the same time: sparse parameter masks must
not be combined with a shared orthonormal transform that mixes active and
frozen raw coefficients.  Preconditioning is now fitted separately inside each
parameter's active support.

## Verification

- unit tests: 27 passed
- pure `invL` optimizer smoke test: chain PASS
- pure `invL` optimizer smoke test: square PASS
- pure `invL` optimizer smoke test: triangular PASS
- mixed support (`m`: pure `invL`, pairing: constant, `gJ`: pure `invL`) with
  orthonormal preconditioning: PASS
- global dry-run confirms pure `invL`, pure `logL_over_L`, pure `invL2` and
  mixed no-constant subsets are generated
