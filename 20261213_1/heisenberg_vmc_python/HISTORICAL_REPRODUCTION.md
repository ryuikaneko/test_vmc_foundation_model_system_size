# Historical reproduction commands (not paper benchmark)

> Preserved from the pre-paper-clean RUNNING.md. These examples use historical optimized seeds and are excluded from the primary blind benchmark. See PAPER_PROTOCOL.md for the canonical paper protocol.

# Running independent-size and shared size-law optimization

Run commands from the repository root:

```bash
cd heisenberg_vmc_clean
export PYTHONPATH=.
```

## 1. Independent optimization at one L

Use `scripts/optimize_size.py`. Parameter order is fixed by each model:

- chain: `m_xy,delta3,gJ`
- square: `m_xy,delta_d,gJ`
- triangular: `m120,d1,d2,gJ,beta_HE`

Examples:

```bash
python scripts/optimize_size.py chain \
  --L 24 --params '0.06,-0.29,-0.03' \
  --niter 200 --eta 0.03 --diag 0.03 \
  --nsamp 800 --ntherm 1500 --validate-every 10 \
  --val-nsamp 3000 --out runs/chain_L24
```

```bash
python scripts/optimize_size.py square \
  --L 6 --params '1.03,0.69,-0.52' \
  --niter 200 --eta 0.03 --diag 0.03 \
  --nsamp 800 --ntherm 1500 --validate-every 10 \
  --val-nsamp 3000 --out runs/square_L6
```

For triangular, `L` is the magnetic-cell linear size and `N=3L^2`; thus
`L=4` means `N=48`:

```bash
python scripts/optimize_size.py triangular \
  --L 4 --params '2.80,-0.36,0.20,-2.50,-0.12' \
  --niter 200 --eta 0.02 --diag 0.04 \
  --nsamp 800 --ntherm 1500 --validate-every 10 \
  --val-nsamp 3000 --out runs/triangular_L4
```

Outputs:

- `history.csv`: every SR update.
- `validation.csv`: independent multi-chain validation checkpoints.
- `best.json`: lowest validation-energy checkpoint and last checkpoint.

After optimization, re-evaluate a chosen parameter vector with
`scripts/run_size.py` using larger statistics.

## 2. Several L values independently

Repeat `optimize_size.py` for each L.  Do not share optimizer state across L.
For example, for the chain:

```bash
for L in 8 12 16 24 32 48; do
  # Replace --params by the corresponding seed from
  # references/historical_reproduction_seeds.csv.
  python scripts/optimize_size.py chain --L "$L" \
    --params '0.10,-0.30,-0.03' \
    --niter 200 --out "runs/chain_L${L}"
done
```

Using the L-specific seeds in `references/historical_reproduction_seeds.csv` is
preferred to the single illustrative seed in the shell loop above.

## 3. Current shared-size 'foundation' model

The current foundation layer is an affine size law, not a neural network:

`x_p(L,N) = sum_k C[p,k] b_k(L,N)`.

Available basis functions are:

- `1`
- `invL`
- `invL2`
- `invN`
- `logL_over_L`

Use `scripts/optimize_foundation.py` to optimize the coefficient matrix `C`
jointly across sizes.  The objective is the mean energy per site across the
listed sizes, with one SR metric assembled from all sizes.

### Chain recommended initialization

```bash
python scripts/optimize_foundation.py chain \
  --sizes 8,12,16,24,32,48 \
  --bases 1,invL2,logL_over_L,invL \
  --coeff-json '[[0,0,0.51,0],[-0.30,0,0,0],[0,0,0,-0.73]]' \
  --niter 200 --eta 0.02 --diag 0.05 \
  --nsamp 500 --ntherm 1200 --validate-every 10 \
  --val-nsamp 1500 --out runs/foundation_chain
```

This initializes

- `m_xy = 0.51 log(L)/L`
- `delta3 = -0.30`
- `gJ = -0.73/L`

while allowing all supplied coefficients to move during optimization.

### Square: no assumed L dependence yet

Start with only a constant basis:

```bash
python scripts/optimize_foundation.py square \
  --sizes 4,6,8,10,12 \
  --bases 1 \
  --coeff-json '[[1.03],[0.69],[-0.52]]' \
  --niter 200 --eta 0.02 --diag 0.05 \
  --out runs/foundation_square_constant
```

Later, after deciding a size law, expand the basis without changing the physics
or sampler.  For example, to allow a possible `1/L` term but initialize it to
zero:

```text
--bases 1,invL
--coeff-json '[[1.03,0],[0.69,0],[-0.52,0]]'
```

### Triangular: no assumed L dependence yet

The current fixed DSL structure remains `lambda_DSL=1`; it is not a trained
coefficient.  A constant shared initialization is:

```bash
python scripts/optimize_foundation.py triangular \
  --sizes 2,4,6,8 \
  --bases 1 \
  --coeff-json '[[2.80],[-0.36],[0.20],[-2.50],[-0.12]]' \
  --niter 200 --eta 0.015 --diag 0.06 \
  --out runs/foundation_triangular_constant
```

Here `N=3L^2`, so the listed sizes correspond to `N=12,48,108,192`.

As with square, a later size dependence can be introduced by adding columns,
for example `--bases 1,invL` with zero initial coefficients in the second
column.

## 4. Evaluate a fitted size law without training

`scripts/run_foundation.py` evaluates a supplied coefficient matrix. Example:

```bash
python scripts/run_foundation.py chain \
  --sizes 8,12,16,24,32,48 \
  --bases 1,invL2,logL_over_L,invL \
  --coeff-json '[[0,0,0.51,0],[-0.30,0,0,0],[0,0,0,-0.73]]' \
  --nsamp 2000 --ntherm 2000
```

## 5. Important distinction

- `run_size.py`: evaluate fixed parameters at one L.
- `optimize_size.py`: train parameters independently at one L.
- `run_foundation.py`: evaluate a fixed shared size law.
- `optimize_foundation.py`: train coefficients of a shared affine size law.

The current foundation model is deliberately only a parameter-provider layer.
A future neural foundation model can implement the same `values(L,N)` interface
and reuse the unchanged BdG builders, log-Pfaffian sampler, observables and
plotting code.

## 6. Optional parameter-wise basis mask

`optimize_foundation.py` keeps the historical behavior by default: **if no mask
option is supplied, every coefficient in the `C[p,k]` matrix is optimized**.
This is useful when a restrictive size law fails and a larger coefficient space
is needed.

For controlled size-law tests, selected coefficients can instead be trained
while all others remain exactly fixed at their initial values.

### Named form (recommended)

For the chain law

- `m_xy = a log(L)/L`
- `delta3 = b`
- `gJ = c/L`

use:

```bash
python scripts/optimize_foundation.py chain \
  --sizes 36,40,44 \
  --bases 1,invL2,logL_over_L,invL \
  --coeff-json '[[0,0,0.51,0],[-0.30,0,0,0],[0,0,0,-0.73]]' \
  --train-bases-json '{"m_xy":["logL_over_L"],"delta3":["1"],"gJ":["invL"]}' \
  --niter 200 --eta 0.02 --diag 0.05 \
  --out runs/foundation_chain_masked
```

Parameters omitted from `--train-bases-json` are fully frozen. An empty list can
also be used to freeze a named parameter explicitly.

### Matrix form

The same mask can be written directly as a 0/1 matrix in the same shape and
ordering as `--coeff-json`:

```text
--train-mask-json '[[0,0,1,0],[1,0,0,0],[0,0,0,1]]'
```

`1` means train and `0` means freeze. `--train-mask-json` and
`--train-bases-json` are mutually exclusive.

### Legacy / large-parameter optimization remains available

Simply omit both mask options:

```bash
python scripts/optimize_foundation.py chain \
  --sizes 36,40,44 \
  --bases 1,invL2,logL_over_L,invL \
  --coeff-json '[[0,0,0.51,0],[-0.30,0,0,0],[0,0,0,-0.73]]' \
  --niter 200 --eta 0.02 --diag 0.05 \
  --out runs/foundation_chain_full
```

This optimizes all 12 coefficients exactly as before. The chosen mask and the
list of trainable coefficient names are recorded in `best.json` for
reproducibility.

## Foundation SR diagnostics

`optimize_foundation.py` now records cross-size SR diagnostics at every iteration.

- `history.csv` includes total gradient/update norms, shared SR-metric eigenvalue/condition diagnostics, pairwise gradient cosines, and per-size SR contribution summaries.
- `sr_diagnostics.csv` stores one row per iteration and system size, including the full gradient vector in foundation-coefficient space and the additive contribution of that size to the final shared SR update.
- `gradient_cosines.csv` stores one row per iteration and pair of sizes.

For each size L, the code first forms its SR force `g_L` in the shared foundation-coefficient space. With M training sizes, the total force is `g = (1/M) sum_L g_L`. If `R` is the regularized shared SR metric, the additive contribution of size L is defined as

`d_L = - R^{-1} g_L / M`,

so that `sum_L d_L` is exactly the final shared update vector before multiplication by the learning rate. The reported `sr_contrib_projection_fraction` is the projection of `d_L` onto the total update divided by the squared total-update norm; these fractions sum to one and may be negative when a size pushes against the final shared direction.

Pairwise `gradient_cosine` values diagnose whether two sizes request compatible (`+1`) or opposing (`-1`) changes in the shared coefficients. The SR metric condition number is also logged because adding nearly redundant size-law bases can make coefficient-space SR ill-conditioned even when the physical parameter law changes only weakly.

The implementation of masks, coefficient-space SR, per-size update decomposition, and gradient-cosine diagnostics is shared by all three models in `common/foundation_sr.py`. Basis evaluation is centralized in `common/size_law.py`. The model modules only provide the common wave-function interface (`PARAM_NAMES`, `build_state`, `n_sites`, Jastrow/phase hooks, etc.).

For a fixed-parameter diagnostic probe without moving the coefficients (`eta=0` internally), use the model-agnostic CLI, for example:

```bash
python scripts/probe_foundation_gradients.py square \
  --sizes 6,8,10,12 \
  --bases 1 \
  --coeff-json '[[1.03],[0.69],[-0.52]]' \
  --nsamp 600 --ntherm 700 \
  --out runs/square_probe.csv
```

The same command works for `chain` and `triangular` by changing the model, sizes, bases, and coefficient matrix.

## Foundation SR basis preconditioning

`optimize_foundation.py` can reparameterize the requested size-law bases on the
training sizes before constructing the SR metric.  This changes only the SR
coordinates, not the physical function family.

For example, with `--bases 1,invL --sizes 4,6,8`,

```bash
python scripts/optimize_foundation.py triangular \
  --sizes 4,6,8 \
  --bases 1,invL \
  --coeff-json '[[2.80,0],[-0.36,0],[0.20,0],[-2.50,0],[-0.12,0]]' \
  --basis-transform orthonormal \
  ...
```

uses an internal coordinate

`z_invL = (1/L - mean_train(1/L)) / std_train(1/L)`

for the two-basis case.  `center-normalize` performs centering/unit-RMS scaling
when a constant is present; for a pure nonconstant model it uses RMS scaling
without centering so the function span is not changed.  `orthonormal` applies
modified Gram-Schmidt.  If the constant basis `1` is present, list it first.
For sparse parameter-wise masks the transform is fitted independently inside
each parameter's active support, so preconditioning cannot reintroduce a
frozen/absent constant coefficient.

The input `--coeff-json` and the public `best_coeff`/`last_coeff` in `best.json`
remain in the original raw basis, so a fitted law is still reported as, e.g.,
`c0 + c1/L`.  Internal transformed coefficients and the fitted transform matrix
are also saved for reproducibility.

## Automatic foundation size-law model selection

Use `scripts/select_foundation_model.py` when the functional form of the size
law should be selected from held-out data rather than chosen by hand.

The default physics-motivated library is

```text
1, invL, logL_over_L, invL2
```

The constant model is always available, but **constant is not mandatory in a
candidate**.  Pure `invL`, pure `logL_over_L`, pure `invL2`, and mixed
no-constant subsets are valid hypotheses.

### Global subset search

```bash
python scripts/select_foundation_model.py square \
  --train-sizes 6,8,10,12 \
  --val-sizes 14 \
  --init-params 0.01,0.01,0.01 \
  --mode global-subsets \
  --basis-transform orthonormal \
  --out runs/select_square
```

With the four-function core library, `global-subsets` tests all 15 nonempty
subsets, including

```text
1
invL
logL_over_L
invL2
1+invL
invL+logL_over_L
...
```

up to the requested `--max-terms` and the number of available training sizes.

### Parameter-wise stepwise search

For different size laws on different variational parameters, use

```bash
--mode parameter-wise-stepwise
```

The historical name `parameter-wise-forward` is accepted as an alias.

The search starts from a constant law, then at each step compares `stay` with
all one-edit support moves for one parameter:

- add a basis term;
- drop a basis term if another remains;
- swap one basis term for another.

The swap is important.  It allows, for example,

```text
m_xy : 1  -> logL_over_L
Delta: 1  -> 1
 gJ  : 1  -> invL
```

without forcing hidden constant terms into the first and third laws.

Every candidate at a step gets the same additional optimization budget.  A
longer initial constant burn-in can be requested with `--base-niter`.

### Blind candidate initialization

`--init-params` describes the initial *physical variational parameters*, not
necessarily raw size-law coefficients.  If a candidate is pure `invL`, for
example, its coefficient is initialized by least-squares projection so that the
candidate approximates the requested physical value (such as 0.01) across the
training sizes.  When stepwise search changes support, the previous optimized
law is projected onto the new support before refinement.

This makes constant-to-pure-law comparisons substantially fairer than setting a
new coefficient arbitrarily to zero.

### Simplicity / constant preference

The numerical best held-out validation energy is found first.  Any candidate
statistically tied with it within `--selection-sigma` combined SEMs remains
eligible.  Among eligible models the selector prefers fewer coefficients and,
at equal dimension, fewer nonconstant coefficients.  Therefore constant wins
an unresolved tie, but a pure decaying law wins if validation resolves its
improvement.

### Optional `1/log(L)` robustness candidate

`1/log(L)` is available as `invLogL`, but is deliberately excluded from the
primary default library because it varies very slowly over modest size ranges.
Add it with

```bash
--include-invlogl
```

for an extended fairness/robustness check.

### Blind clean-room example

```bash
python scripts/select_foundation_model.py chain \
  --train-sizes 36,40,44,48,52 \
  --val-sizes 56,60 \
  --init-params 0.01,0.01,0.01 \
  --mode parameter-wise-stepwise \
  --basis-transform orthonormal \
  --base-niter 100 \
  --niter 30 \
  --train-val-npairs 16 \
  --val-npairs 16 \
  --out runs/chain_cleanroom
```

Final publication test sizes should remain disjoint from both training and
validation.  After the selected law is frozen, recompute final observables with
the usual high-statistics pair/sample budget and only then run independent
size-specific optimization as a benchmark.

For full details see `MODEL_SELECTION.md`.

## Optional adaptive SR stability controls

For BdG-sensitive triangular runs, `optimize_foundation.py`, `optimize_size.py`, and
`select_foundation_model.py` accept adaptive finite-difference settings.  Example:

```bash
python scripts/optimize_foundation.py triangular \
  --sizes 4,6,8 --bases 1 \
  --coeff-json '[[1.5],[0.01],[-0.01],[-0.01],[0.01]]' \
  --adaptive-hrel-list 3e-6,1e-6,3e-7,1e-7 \
  --adaptive-condition-max 1e6 --adaptive-gradient-max 1.0 \
  --trust-radius 0.0025 --diag 0.30 --eta 0.012
```

See `ADAPTIVE_SR_NOTES.md` for semantics and diagnostics.
