# Adaptive finite-difference SR and physical trust radius

> Paper-clean note: the primary paper protocol is frozen in `PAPER_PROTOCOL.md`; this file documents implementation details and historical development context.


The canonical optimizers support an optional numerical-stability mode for BdG-sensitive states.
It does not change the variational ansatz or the energy objective.

## Adaptive finite differences

Use, for example,

```bash
--adaptive-hrel-list 3e-6,1e-6,3e-7,1e-7 \
--adaptive-condition-max 1e6 \
--adaptive-gradient-max 1.0
```

For each SR iteration, Monte Carlo configurations are sampled once.  Every candidate finite-difference
step is evaluated on those same configurations.  Candidates are tried in the listed order and the first
candidate whose regularized shared SR metric condition number and shared gradient norm are within the
specified limits is accepted.  If no candidate is acceptable, the update is skipped rather than applying
an untrusted numerical derivative.

The chosen step is written as `selected_hrel` in `history.csv`.

## Physical trust radius

Use

```bash
--trust-radius 0.0025
```

to bound

\[
\max_L \|\Delta\theta(L)\|_2
\]

for one SR iteration.  The radius is imposed after the nominal learning rate, in physical variational
parameter space, not in transformed coefficient coordinates.  This makes the definition invariant to
orthonormal/center-normalized size-law coordinates.

`history.csv` records `trust_scale`, `unscaled_max_physical_step`, and `max_physical_step`.

## Triangular blind-start recommendation from the conditioning study

A useful blind ordered seed is

```text
(m120, d1, d2, gJ, beta_HE) = (1.5, 0.01, -0.01, -0.01, 0.01)
```

with a conservative initial shared burn-in such as

```text
adaptive hrel: 3e-6,1e-6,3e-7,1e-7
condition max: 1e6
gradient max: 1.0
diag: 0.30
eta: 0.01--0.012
trust radius: 0.002--0.0025
```

A larger trust radius (0.01) was numerically stable in a short probe but did not improve the high-statistic
mean energy, so it is not the default recommendation.
