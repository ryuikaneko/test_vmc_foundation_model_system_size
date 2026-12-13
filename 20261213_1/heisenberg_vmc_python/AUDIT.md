# Code audit and refactor status

## Summary

| question | historical code | clean canonical code |
|---|---|---|
| stores Pfaffian stably in log form? | **No**: raw complex Pfaffian was accumulated | **Yes**: `(log|Pf|, unit phase)` |
| absolute Pf needed in SR finite differences? | **Yes** in some 1D paths | **No**: relative amplitudes come from log/phase |
| RBM/projection dead machinery removed? | **No**, empty/dummy arrays and identity projectors remained | **Yes** |
| chain/square/tri share sampler? | partial / duplicated wrappers | **Yes** |
| shared BdG conversion? | duplicated | **Yes**, `common/bdg.py` |
| direct-size / foundation code path common? | partial | **Yes**, `ParameterProvider -> evaluate_provider` |
| quantity-aware finite-size plots? | mixed; V-score and raw S2 were sometimes fit with energy-like variables | **Yes** |
| literature observable conventions explicit? | incomplete | **Yes**, documented in `references/README.md` |

## Numerical regression checks performed during refactor

At representative current parameters, clean builders were compared to the
pre-refactor reduced builders before deleting dead RBM/projection plumbing.
Maximum elementwise changes in the Pfaffian kernel were at floating-point
roundoff:

- chain: `0.0`
- square: `~2e-16` (and `0.0` after the static-component refactor)
- triangular current DSL ansatz: `~4e-16` (and `0.0` after common BdG refactor)

Jastrow bases were likewise checked at roundoff accuracy.

Core tests check:

- `Pf(A)^2 = det(A)` on random complex antisymmetric matrices;
- accepted rank-4 update agrees with a full refresh in log magnitude, phase and
  inverse matrix;
- scaled matrices with an absolute Pfaffian far beyond floating-point range
  still have a finite `log|Pf|`;
- `d log Pf = 1/2 Tr(A^{-1} dA)` against finite differences;
- direct parameters and a constant foundation size-law build identical kernels;
- direct and foundation providers give identical seeded VMC outputs;
- all model kernels are finite and antisymmetric.

## Performance changes

See `examples/refactor_benchmark.txt`.  The benchmark is deliberately labeled
as a *microbenchmark* rather than an end-to-end VMC claim.

The largest structural wins are:

1. `G=A^{-1}F_selected` uses matrix multiplication.
2. chain no longer diagonalizes an unused second twist when `c0=0`.
3. square and triangular cache static BdG components for each size.
4. no projector loops, symmetry-amplitude sums or RBM calls are executed.

## Plot audit

### Energy

- 1D: leading `L^-2` scaling; exact finite-L ED and exact Bethe TL shown.
- square: `L^-3=N^-3/2`; Sandvik 2026 periodic SSE points and the published
  chiral-perturbation leading correction form are shown.
- triangular: `N^-3/2`; different torus families/methods are marked separately.
  No single fit is drawn through incompatible cluster families.

### V-score

No universal energy-like finite-size law is assumed.  It is displayed against
`1/N` as a convergence diagnostic with exact target zero, with no forced fit.

### Total spin

Raw `<S_tot^2>` is plotted against `N`; it is not linearly extrapolated against
`1/L` or the energy scaling variable.  An additional intensive diagnostic
`<S_tot^2>/N` is shown against the inverse linear size.  Exact-singlet zero is
shown; triangular GFMC+SR finite values are available for comparison.

### Magnetic order

- chain diagonal staggered `Mz^2`: `(ln L)^(3/2)/L`.
- square `Mz^2`: `1/L`, with Sandvik's `m_s^2` converted to the code convention.
- triangular `Mz^2`: `N^-1/2`; only reference data with the same observable
  normalization are mixed on the plot.

### 1D structure factor

`S(pi)/(ln L)^(3/2)` is plotted against `1/ln L`.  The exact finite-L ED points
and the asymptotic coefficient derived from Affleck's exact staggered
correlation amplitude are shown.

## Why the historical directory is not overwritten

The old code contains the exact machinery used for earlier numerical results.
Overwriting it would make reproduction harder.  The clean directory is instead
made self-contained and is the recommended base for all subsequent work.

## 2026-12-12 reference maintenance

- Added `chain/bethe.py`, a finite-size periodic XXX Bethe solver using the
  logarithmic Bethe equations and analytic Gaudin matrix.
- Added generated `references/chain_bethe_finite.csv` (`L=8,12,...,256`) and a
  generator script.  Energies reproduce ED at all overlapping sizes.
- Added `references/triangular_three_Mz2_literature.csv` in the corrected classical-normalized `3<M_z^2>` convention, including finite-size Capriotti data and sqrt(2)-corrected Viteritti points.  White/Chernyshev gives `M/M_classical=0.410(30)`.
- Kept Viteritti et al.'s printed `M=0.148(1)` and the project-requested
  `sqrt(2)` ±Q Bragg-peak correction (`M/M_classical=0.418607`) as separate
  rows; conventions are not silently mixed.
