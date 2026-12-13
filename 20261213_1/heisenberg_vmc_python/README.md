# Clean projection-free Pfaffian VMC code (2026-12-12)

This directory is the canonical simplified implementation for the current
**chain / square / triangular Heisenberg VMC ansätze**.  The historical v5
project is intentionally left untouched for reproducibility; new work should
start here.

## What changed

1. **Stable Pfaffian state**
   - Production sampling never stores the absolute complex Pfaffian.
   - The state is stored as `(log|Pf|, phase)` where `phase` has unit modulus.
   - Metropolis decisions and local energies use fast Pfaffian **ratios**.
   - Accepted moves update `log|Pf| += log|ratio|` and the unit phase.
   - A direct refresh is done periodically; exact zero-Pfaffian initial
     configurations are rejected and a numerically singular inverse has a
     pseudoinverse fallback.
   - `pfaffian_elimination_compat()` exists only for tests/compatibility.

   Keeping magnitude and phase separately is preferable to storing a single
   complex logarithm, because it avoids both overflow/underflow and branch-cut
   bookkeeping for `arg(Pf)`.

2. **No RBM / no momentum or point-group projection**
   - There are no empty RBM arrays, identity permutation tables, projector
     loops, or projected-amplitude sums in the production path.
   - The sampler is a single projection-free implementation shared by all
     three geometries.

3. **Shared code**
   - `common/pfaffian.py`: log-Pfaffian, ratios, rank-4 accepted-move update.
   - `common/bdg.py`: common BdG -> Thouless/Pfaffian-kernel conversion.
   - `common/jastrow.py`: Jastrow field and O(N) accepted-move update.
   - `common/vmc.py`: Heisenberg local energy, observables and Metropolis.
   - `common/runner.py`: the one evaluation path for all models and sizes.
   - `common/optimization.py`: SR/log-derivative helpers without absolute Pf.
   - `common/size_law.py`: direct-size and foundation-size parameter providers.

   Geometry-specific directories contain only the actual physics needed to
   build `F`, `V`, bonds, order-parameter phases and (for triangular) the
   Huse-Elser hypergraph.

4. **Direct-size and foundation runs share the same physics path**
   Both are `ParameterProvider -> model.build_state() -> common.runner ->
   common.vmc.sample()`.  The foundation layer only changes how parameters are
   generated as a function of size; it does not duplicate a sampler or model.

## Current ansätze

- **chain**: `(m_xy, delta3, gJ)`
- **square**: `(m_xy, delta_d, gJ)` with fixed boundary twist `(1,-1)`
- **triangular**: `(m120, d1, d2, gJ, beta_HE)` with the current best fixed
  staggered `pi/0`-flux DSL hopping.  The discarded triplet is not included.

## Example commands

Single size:

```bash
PYTHONPATH=. python scripts/run_size.py chain \
  --L 24 --params '0.10,-0.30,-0.03' --nsamp 2000
```

A size law (same evaluator):

```bash
PYTHONPATH=. python scripts/run_foundation.py chain \
  --sizes 8,12,16,24,32 \
  --bases 1,invL2,logL_over_L,invL \
  --coeff-json '[[0,0,0.51,0],[-0.30,0,0,0],[0,0,0,-0.73]]'
```

Scaling plots:

```bash
python scripts/make_scaling_plots.py square examples/square_current_results.csv \
  --out examples/plots_square
```

Tests:

```bash
PYTHONPATH=. python tests/test_core.py
PYTHONPATH=. python tests/test_api.py
PYTHONPATH=. python tests/test_runner_shared.py
PYTHONPATH=. python tests/test_models.py
PYTHONPATH=. python tests/test_references.py
PYTHONPATH=. python tests/test_foundation_mask.py
```

Microbenchmark:

```bash
PYTHONPATH=. python scripts/benchmark_refactor.py
```

## Plotting conventions

`make_scaling_plots.py` deliberately uses **quantity-dependent** size variables.
It does *not* force all observables onto the energy scaling law.

| model / quantity | x axis | reference behavior |
|---|---|---|
| chain energy | `1/L^2` | Bethe thermodynamic limit + exact finite-L ED |
| chain V-score | `1/N` | diagnostic only, no forced fit |
| chain `S_tot^2` | raw vs `N`; also `S_tot^2/N` vs `1/L` | exact singlet is zero |
| chain `Mz^2` | `(ln L)^(3/2)/L` | exact finite-L ED + zero TL |
| chain `S(pi)/(ln L)^(3/2)` | `1/ln L` | exact finite-L ED + Affleck asymptotic amplitude |
| square energy | `N^(-3/2)=L^(-3)` | Sandvik SSE finite-L + chiral-PT correction form |
| square V-score | `1/N` | diagnostic only |
| square `S_tot^2` | raw vs `N`; intensive diagnostic vs `1/L` | exact singlet is zero |
| square `Mz^2` | `N^(-1/2)=1/L` | Sandvik finite-L after observable-convention conversion |
| triangular energy | `N^(-3/2)` | finite references kept by cluster/method family; no mixed-family fit |
| triangular V-score | `1/N` | diagnostic only |
| triangular `S_tot^2` | raw vs `N`; intensive diagnostic vs `N^(-1/2)` | GFMC+SR finite points optionally overlaid |
| triangular `Mz^2` | `N^(-1/2)` | only same-convention ED is overlaid |

See `references/README.md` for provenance and normalization details.

## Performance notes

The cleanup is primarily about numerical stability and removing dead code, but
there are concrete speedups as well.  On the included microbenchmark:

- `build_G = A^{-1} F_selected`: BLAS matrix multiply instead of three Python/
  Numba loops (several-fold faster in the isolated kernel benchmark).
- reduced chain with `c0=0`: skips the unused second twist BdG diagonalization
  (about 1.6--2x faster for the chain builder around L=48 on this machine).
- square/triangular cache static hopping/AF/pairing basis matrices per size.
- geometry and long-range Jastrow bases are cached.

End-to-end speedup can be much smaller because BdG diagonalization, Pfaffian
rank updates and `S_tot^2` pair estimators dominate at larger sizes.  The code
does not advertise a global speedup from the microbenchmarks.

## Important limitation

Log-Pfaffian storage removes overflow/underflow in the **amplitude magnitude**.
It does not magically cure an ill-conditioned selected Pfaffian matrix.  The
code therefore still periodically refreshes `A^{-1}` and has a pseudoinverse
fallback.  If a future ansatz creates many near-nodal configurations, condition
monitoring should be added rather than reconstructing absolute Pfaffians.

### Added reference solvers/data

- `chain/bethe.py`: finite-size periodic XXX Bethe solver (energy), with
  `scripts/generate_bethe_chain_reference.py` and checked-in
  `references/chain_bethe_finite.csv` through L=256.
- `references/triangular_three_Mz2_literature.csv`: finite/TL literature points in the corrected classical-normalized `3<M_z^2>` convention
  from White/Chernyshev and later literature.  The Viteritti value printed in
  arXiv:2602.02665 and the project `sqrt(2)` ±Q Bragg-peak correction are stored
  as distinct rows so conventions are never silently mixed.

## Reproducible ansatz definitions and initialization policy

See `ANSATZ_REFERENCE.md` for the exact current wave-function content and
trainable parameter counts.  Paper-facing initialization is defined separately
from historical reproduction starts:

- `PAPER_PROTOCOL.md`: canonical blind/fair benchmark protocol.
- `references/paper_benchmark_seed_candidates.csv`: paper-clean seed policy.
- `references/historical_reproduction_seeds.csv`: old optimized starts retained
  only for historical reproduction or post-freeze comparison.
- `references/initial_parameter_seeds.csv`: compatibility copy of the
  paper-clean seed-candidate table; it no longer contains optimized historical
  seeds.

No production optimizer chooses a model-specific seed internally.

For the exact chain/square/triangular BdG matrix conventions, see
`BDG_HAMILTONIANS.md`.

## Optimization commands

`run_size.py` and `run_foundation.py` evaluate fixed parameters.  The training
counterparts are:

- `scripts/optimize_size.py`: independent SR optimization at one L.
- `scripts/optimize_foundation.py`: joint SR optimization of an affine size law
  `x_p(L)=sum_k C[p,k] b_k(L,N)` across several L values.

Examples are given by `python scripts/optimize_size.py --help` and
`python scripts/optimize_foundation.py --help`.  The current foundation layer is
only a size-law provider, not a neural network; changing the L-dependence later
does not change the BdG/VMC code path.

### Foundation coefficient masking

`optimize_foundation.py` now supports optional parameter-wise basis masks. The
feature is strictly opt-in: with no mask argument, all affine size-law
coefficients are optimized exactly as in the original implementation. See
`RUNNING.md` for `--train-bases-json` and `--train-mask-json` examples.

### Shared foundation-SR implementation

Foundation-model SR is model agnostic. `common/foundation_sr.py` contains the shared coefficient-space SR step, train-mask handling, per-size gradient diagnostics, pairwise gradient cosines, and the additive decomposition of the final SR update. `common/size_law.py` owns basis evaluation. Chain, square and triangular therefore use the same optimizer/diagnostic implementation; model-specific files only construct their wave functions and model hooks. `scripts/optimize_foundation.py` and `scripts/probe_foundation_gradients.py` are thin CLI/logging front ends.

### Stable foundation-SR coordinates

Shared size-law optimization supports `--basis-transform center-normalize` and
`--basis-transform orthonormal`.  The transform is fitted using only the
training sizes and is an invertible linear reparameterization, so it does not
change the represented size-law family.  Sparse parameter-wise masks are
preconditioned inside each parameter's active raw support, preventing a hidden
constant term from being reintroduced into a pure `1/L` or `log(L)/L` law.

### Automatic size-law selection

`scripts/select_foundation_model.py` can select the foundation size-law from
held-out validation sizes instead of fixing it by hand.  The default candidate
library is `1,invL,logL_over_L,invL2`, and the constant term is *not* mandatory:
pure `1/L`, pure `log(L)/L`, pure `1/L^2`, and mixed no-constant laws are valid
candidates.  Parameter-wise stepwise search can add, drop, or swap supports, so
different variational parameters may discover different asymptotic laws.
Statistically tied models are resolved in favor of simpler/constant structure.
`invLogL` is optional (`--include-invlogl`).  See `MODEL_SELECTION.md`.
