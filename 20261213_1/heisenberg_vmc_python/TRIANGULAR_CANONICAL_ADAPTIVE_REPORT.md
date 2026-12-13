# Triangular canonical adaptive-SR implementation and burn-in

## Canonical implementation

The shared optimizer now supports optional adaptive finite-difference steps and a trust radius in physical parameter space.

Adaptive finite differences reuse the same Monte Carlo configurations while trying the requested `hrel` candidates in order. The first candidate satisfying the regularized shared-SR condition-number and gradient-norm thresholds is accepted. If none is acceptable, the SR update is skipped rather than applying an untrusted derivative.

The trust radius bounds

\[
\max_L \|\Delta\theta(L)\|_2
\]

after the nominal learning rate. This is imposed in physical variational-parameter space, so it remains meaningful under transformed size-law coefficient coordinates.

The same options are available through:

- `scripts/optimize_foundation.py`
- `scripts/optimize_size.py`
- `scripts/select_foundation_model.py`

Legacy fixed-`hrel` behavior remains the default unless the adaptive options are explicitly supplied.

Regression status: **29 tests passed**. A model-selection dry run also verified that adaptive/trust settings are forwarded to the foundation optimizer.

## Triangular shared burn-in

Blind ordered seed:

\[
(m_{120},d_1,d_2,g_J,\beta_{HE})=(1.5,0.01,-0.01,-0.01,0.01).
\]

Training sizes: `L=4,6,8`, corresponding to `N=48,108,192`.

Conservative adaptive settings:

- `adaptive-hrel-list = 3e-6,1e-6,3e-7,1e-7`
- `adaptive-condition-max = 1e6`
- `adaptive-gradient-max = 1.0`
- `diag = 0.30`
- `eta = 0.010--0.012`
- physical trust radius `0.002--0.0025`

Approximately 16 conservative SR iterations were accumulated through checkpointed chunks. The adaptive mechanism selected smaller finite-difference steps when required; in the later chunk it used `3e-7 -> 1e-6 -> 1e-6`. No `1e20--1e100` SR-condition blow-up occurred.

Conservative final parameters used for high-statistics reevaluation:

\[
(1.50030161,\ 0.00978241,\ -0.01012008,\ -0.01529970,\ 0.00984291).
\]

High-statistics equal-size mean energy density changed from

\[
-0.5376096 \quad\to\quad -0.5385992.
\]

The improvement is modest and concentrated mainly at `L=4`; `L=6,8` remained nearly flat. Thus this is a numerically stable burn-in, not a claim of convergence to the final triangular optimum.

The corresponding `8 S(Q)/N` values after the conservative burn-in were approximately

- `L=4`: 0.695
- `L=6`: 0.694
- `L=8`: 0.671

so the state remains clearly 120-degree ordered.

## Larger trust-radius probe

A short follow-up used `eta=0.02` and trust radius `0.01`. It remained numerically stable and moved the pairing parameters more rapidly, but the high-statistics equal-size mean energy was

\[
-0.5381390,
\]

which did **not** improve on the conservative run. Therefore the larger radius is not adopted as the canonical triangular default.

Recommended next triangular step: continue the conservative adaptive burn-in with larger Monte Carlo statistics and enough iterations for `d1,d2,gJ,beta_HE` to equilibrate before running automatic size-law selection.
