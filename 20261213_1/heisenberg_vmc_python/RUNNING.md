# Running the paper-clean canonical protocol

Run commands from the repository root:

```bash
export PYTHONPATH=.
```

The methodological source of truth is [`PAPER_PROTOCOL.md`](PAPER_PROTOCOL.md).
Historical optimized starts are isolated in
[`HISTORICAL_REPRODUCTION.md`](HISTORICAL_REPRODUCTION.md) and
`references/historical_reproduction_seeds.csv`.

## 1. Parameter order

- chain: `m_xy,delta3,gJ`
- square: `m_xy,delta_d,gJ`
- triangular: `m120,d1,d2,gJ,beta_HE`

`t1=1` is fixed.  Triangular also keeps `lambda_DSL=1` fixed.

## 2. Paper-clean blind initialization

### Chain

Use the fixed weak-AF seed:

```text
0.01,0.01,-0.01
```

Example single-size run:

```bash
python scripts/optimize_size.py chain \
  --L 24 --params '0.01,0.01,-0.01' \
  --niter 100 --eta 0.03 --diag 0.03 \
  --nsamp 800 --ntherm 1500 --out runs/paper_chain_L24
```

### Square and triangular: ordered-2D AF prescreen

Before burn-in, compare the raw unoptimized candidates

```text
m_AF = 0.5, 1.0, 1.5
```

on **training sizes only**, with identical MC seeds/budget and energy density as
the only score.  The exact parameter vectors and tie rule are in
`references/paper_benchmark_seed_candidates.csv`.

Do not inspect validation/test sizes or magnetic observables during this
prescreen.

For example, square raw candidates use constant laws

```text
[[0.50],[ 0.01],[-0.01]]
[[1.00],[ 0.01],[-0.01]]
[[1.50],[ 0.01],[-0.01]]
```

and triangular raw candidates use

```text
[[0.50],[ 0.01],[-0.01],[-0.01],[ 0.01]]
[[1.00],[ 0.01],[-0.01],[-0.01],[ 0.01]]
[[1.50],[ 0.01],[-0.01],[-0.01],[ 0.01]]
```

with `--bases 1` in `scripts/run_foundation.py`.

## 3. Shared constant burn-in

The foundation layer is an affine parameter provider

```text
x_p(L,N) = sum_k C[p,k] b_k(L,N)
```

and the objective is the equal-size mean energy density.

Chain paper split:

```bash
python scripts/optimize_foundation.py chain \
  --sizes 16,24,32 \
  --bases 1 \
  --coeff-json '[[0.01],[0.01],[-0.01]]' \
  --basis-transform orthonormal \
  --niter 100 --eta 0.02 --diag 0.05 \
  --nsamp 500 --ntherm 1200 \
  --out runs/paper_chain_constant
```

For square and triangular, replace the AF entry by the winner of the ordered-2D
training-only prescreen.  The remaining entries stay at their small blind
values at the start of constant burn-in.

For triangular, use the adaptive finite-difference safety settings established
from training-size conditioning diagnostics:

```text
--adaptive-hrel-list 3e-6,1e-6,3e-7,1e-7
--adaptive-condition-max 1e6
--adaptive-gradient-max 1.0
--trust-radius 0.0025
```

Record `selected_hrel`, SR condition, and `trust_scale` from `history.csv`.

## 4. Automatic size-law selection

Primary candidate library:

```text
1,invL,logL_over_L,invL2
```

Primary mode:

```text
parameter-wise-stepwise
```

Constant terms are available but not compulsory; pure `1/L` and
`log(L)/L` laws are valid candidates.

Example chain command:

```bash
python scripts/select_foundation_model.py chain \
  --train-sizes 16,24,32 \
  --val-sizes 64 \
  --init-params '0.01,0.01,-0.01' \
  --basis-library '1,invL,logL_over_L,invL2' \
  --mode parameter-wise-stepwise \
  --basis-transform orthonormal \
  --selection-sigma 1.0 \
  --out runs/paper_chain_selection
```

Square uses the same selector with training `6,8,10` and validation `12`.
Triangular uses training `4,6,8` and validation `12`, plus the adaptive-FD and
trust-radius arguments above.

Within every selector step, `stay` and all one-edit neighbors receive the same
additional SR budget.  After low/medium-stat screening, finalists that can
affect the one-SEM decision must be re-evaluated with common high-stat
validation seeds before freezing the model.

`invLogL` is excluded from the primary analysis.  Use `--include-invlogl` only
for a separately labeled robustness analysis.

## 5. Post-freeze evaluation

Use `scripts/run_foundation.py` or `scripts/run_size.py` only after the law is
frozen.  Magnetic observables, structure factors, V-score, and test sizes do
not participate in model selection.

Previously inspected sizes are listed in `PAPER_PROTOCOL.md`; do not relabel
them as pristine unseen tests.  A new confirmatory paper rerun must record fresh
test sizes before running them.

## 6. Output files to retain

For every paper-facing run retain at least:

- `history.csv`
- `sr_diagnostics.csv`
- `gradient_cosines.csv` when generated
- `validation.csv`
- `best.json` / `selection.json`
- exact command line or run manifest
- archive hash and protocol ID `paper-clean-v1`

## 7. Historical reproduction

Old optimized starts and commands remain available for reproducing earlier
experiments, but are outside the primary blind benchmark:

- `references/historical_reproduction_seeds.csv`
- `HISTORICAL_REPRODUCTION.md`
