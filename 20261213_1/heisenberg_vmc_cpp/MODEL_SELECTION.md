# Automatic size-law model selection

> Paper-clean note: the primary paper protocol is frozen in `PAPER_PROTOCOL.md`; this file documents implementation details and historical development context.


The automatic selector compares size-law hypotheses on held-out validation
sizes.  It is shared by chain, square and triangular calculations.

**Current production implementation:** the same selector, candidate projection, support-preserving basis transforms, and one-SEM selection rule are implemented in the shared C++ foundation layer and exposed as `vmc_run model-select`.  The Python implementation is retained as a golden/reference implementation, not as a production dependency.

## Primary candidate library

The default library is

\[
\{1,\;L^{-1},\;\log L/L,\;L^{-2}\}.
\]

The constant basis is **available but not mandatory**.  The selector can test
pure laws such as

\[
x(L)=a/L,\qquad x(L)=a\log L/L,\qquad x(L)=a/L^2,
\]

as well as mixed laws such as `1+invL`, `invL+logL_over_L`, etc.
`invLogL = 1/log(L)` is available only as an optional extended robustness
candidate.

## Numerical basis preconditioning

`orthonormal` is the recommended SR coordinate system.  It does not change the
raw physical function family.

For sparse parameter-wise models, basis transforms are fitted **inside each
parameter's active raw support only**.  Thus a parameter whose candidate law is
pure `invL` cannot acquire a hidden constant coefficient through the
orthonormalization transform.

If a candidate basis has no constant term, orthonormalization is performed
without subtracting a mean; subtracting a mean would introduce a constant
outside the candidate span.  `center-normalize` similarly uses RMS scaling
without centering when no constant is present.

## Candidate initialization

`--init-params` specifies physical initial parameter values, e.g. all 0.01 for
a blind clean-room run.  For a candidate that cannot represent a constant
exactly (for example pure `invL`), its raw coefficients are initialized by
least-squares projection of those physical starting values over the declared
training sizes.

When a stepwise candidate is spawned from an already optimized law, the old law
is projected onto the new candidate support on the training sizes.  This makes
constant -> pure-decaying swaps fair and avoids arbitrary zero starts.

## Selection rule

Candidate laws are evaluated on separate validation sizes.  Let the numerical
best validation energy be \(E_*\) with SEM \(s_*\).  A candidate with validation
energy \(E\) and SEM \(s\) is treated as statistically tied when

\[
E-E_* \leq n_\sigma\sqrt{s^2+s_*^2},
\]

where `--selection-sigma` gives \(n_\sigma\) (default 1).

Among tied candidates the selector prefers, in order:

1. fewer trainable coefficients;
2. fewer nonconstant trainable coefficients;
3. fewer parameters lacking a constant coefficient;
4. fewer distinct basis functions.

Therefore a constant law wins an unresolved tie, but a pure decaying law wins
when its held-out energy improvement is statistically resolved.

## Search modes

### `global-subsets`

Exhaustively tests every nonempty subset of the common basis library.  With the
four-function core library this gives 15 candidates rather than the historical
8 constant-containing candidates.

This mode uses the same basis subset for every variational parameter.

### `parameter-wise-stepwise` (recommended)

Starts from a constant law for every variational parameter, then compares the
continued current model (`stay`) against all one-edit support neighbors:

- add one basis term;
- drop one basis term when another remains;
- swap one active basis for one inactive basis.

The swap move is crucial: from a one-term constant model it can directly test
pure `invL`, pure `logL_over_L`, etc.  The historical CLI name
`parameter-wise-forward` is retained as an alias for this corrected stepwise
search.

Every candidate at a step receives the same additional SR iteration budget.
The initial constant relaxation may use a longer budget via `--base-niter`.

The stepwise search is greedy rather than exhaustive over all per-parameter
support combinations; this is deliberate because a full search scales
combinatorially for triangular's five variational parameters.

## `1/log(L)`

`invLogL = 1/log(L)` is implemented but is not part of the primary default
library.  On modest size ranges it can mimic a constant and is easy to overfit.
Use `--include-invlogl` for a fairness/robustness appendix or when physics
specifically motivates logarithmically slow corrections.

## Clean benchmark protocol

For publication-quality tests, use disjoint training, validation and final test
sizes.  Test sizes must not influence basis selection, initialization or early
stopping.  After freezing the selected law, evaluate test-size observables with
no size-specific reoptimization.  Independent size-specific optimization may
then be run only as a benchmark.

For blind initialization, use the same physical initial values (for example
0.01) for every training size and allow the candidate projection machinery to
map that physical initialization into each candidate's raw coefficient basis.
