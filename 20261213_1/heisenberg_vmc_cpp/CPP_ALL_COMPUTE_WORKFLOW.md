# C++-only computation workflow (Python is plotting only)

This is the production workflow for the paper-clean VMC package.

All Monte Carlo sampling, model construction, SR optimization, size-law basis
preconditioning, automatic size-law model selection, held-out validation,
post-freeze observable evaluation, and finite-size Bethe reference generation
can be run by the C++17 executable `vmc_run`.

Python is not required by a production job.  The only Python program in the
minimal production package is `scripts/make_scaling_plots.py` (plus its static
reference CSV inputs).  The integrated development archive additionally keeps
the original Python implementation as an independent golden reference for
cross-language regression tests.

## 1. Build

Production build without Python correctness tests:

```bash
cmake -S . -B build \
  -DVMC_ENABLE_MPI=ON \
  -DVMC_REQUIRE_MPI=ON \
  -DVMC_BUILD_CROSS_LANGUAGE_TESTS=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On the Mac used during migration, CMake selected MacPorts OpenMPI.  Launch the
result with the same MPI implementation, e.g.

```bash
/opt/local/bin/mpiexec -np 4 ./build/cpp/vmc_run ...
```

Do not launch an OpenMPI-linked executable with Conda MPICH/Hydra.

Development build with the Python golden-reference tests enabled:

```bash
cmake -S . -B build \
  -DPython3_EXECUTABLE="$HOME/miniforge3/envs/ml/bin/python" \
  -DVMC_ENABLE_MPI=ON \
  -DVMC_BUILD_CROSS_LANGUAGE_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 2. Production command map

| old Python role | C++ production command |
|---|---|
| `optimize_size.py` | `vmc_run optimize MODEL` |
| `run_size.py` | `vmc_run evaluate MODEL` |
| `optimize_foundation.py` | `vmc_run foundation-optimize MODEL` |
| `run_foundation.py` | `vmc_run evaluate-law MODEL` |
| `select_foundation_model.py` | `vmc_run model-select MODEL` |
| AF seed prescreen in the paper protocol | `vmc_run prescreen-af MODEL` |
| `probe_foundation_gradients.py` | repeated `vmc_run foundation-optimize ... --niter 1 --eta 0` jobs |
| `generate_bethe_chain_reference.py` | `vmc_run bethe-reference chain` |
| `make_scaling_plots.py` | remains Python plotting |

`benchmark_refactor.py` was a development microbenchmark rather than a paper
calculation and is not part of the C++ production workflow.

## 3. What is shared across chain / square / triangular

The following are common C++ foundation-layer code, not model-specific code:

- named size bases: `1`, `invL`, `invL2`, `invN`, `logL_over_L`, optional `invLogL`;
- raw/internal coefficient conversion;
- parameter-wise support masks;
- support-preserving basis transforms (`none`, `center-normalize`, `orthonormal`);
- candidate projection by least squares on training sizes;
- global-subset candidate generation;
- parameter-wise stepwise `stay/add/drop/swap` search;
- streaming multi-size SR;
- adaptive finite differences;
- physical-space trust radius;
- held-out validation energy and propagated SEM;
- one-combined-SEM simplicity selection.

Only the model builder differs:

- chain: `(m_xy, delta3, gJ)`;
- square: `(m_xy, delta_d, gJ)`;
- triangular: `(m120, d1, d2, gJ, beta_HE)`.

## 4. Basis orthonormalization

Use

```text
--basis-transform orthonormal
```

for multi-basis foundation optimization/model selection.

The transform is fitted from the declared training sizes only.  It is purely
linear algebra and uses no Monte Carlo data.  For sparse parameter-wise laws,
each physical parameter is transformed only inside its active raw support.
Therefore a pure `invL` or pure `logL_over_L` law cannot acquire a hidden
constant term.

If a support contains `1`, the constant is kept exactly constant while the
nonconstant columns are centered/orthogonalized against it.  If a support has
no constant, no mean subtraction is performed, because subtracting a mean
would change the candidate function span.

The final saved coefficients are always converted back to the named raw basis.

## 5. Single-size SR optimization: energy path only

```bash
/opt/local/bin/mpiexec -np 8 ./build/cpp/vmc_run optimize square \
  --L 16 \
  --params 1.0,0.01,-0.01 \
  --niter 200 \
  --nsamp 20000 \
  --initial-therm-sweeps 100 \
  --retherm-sweeps 5 \
  --stride-sweeps 1 \
  --adaptive-hrel-list 3e-6,1e-6,3e-7,1e-7 \
  --adaptive-condition-max 1e6 \
  --adaptive-gradient-max 1.0 \
  --trust-radius 0.0025 \
  --out results/square_L16
```

Optimization intentionally measures only local energy / variance diagnostics
and the SR sufficient statistics.  It does not evaluate `S(Q)`, `Mz2`, or
`S_tot^2`.

## 6. Shared foundation optimization

Example with an explicit support mask:

```bash
/opt/local/bin/mpiexec -np 16 ./build/cpp/vmc_run foundation-optimize chain \
  --sizes 36,72,108,144,180 \
  --bases 1,invL,logL_over_L \
  --coeff '0,0,0.52;-0.30,0,0;0,-0.70,0' \
  --train-mask '0,0,1;1,0,0;0,1,0' \
  --basis-transform orthonormal \
  --niter 200 \
  --nsamp 20000 \
  --initial-therm-sweeps 100 \
  --retherm-sweeps 5 \
  --stride-sweeps 1 \
  --out results/chain_foundation
```

Per-size SR objects are converted into coefficient space and then averaged with
equal size weight, matching the paper-clean objective.

## 7. Automatic size-law model selection

The primary paper-clean mode is parameter-wise stepwise search:

```bash
/opt/local/bin/mpiexec -np 16 ./build/cpp/vmc_run model-select square \
  --train-sizes 6,8,10 \
  --val-sizes 12 \
  --init-params 1.0,0.01,-0.01 \
  --basis-library 1,invL,logL_over_L,invL2 \
  --mode parameter-wise-stepwise \
  --basis-transform orthonormal \
  --base-niter 200 \
  --niter 100 \
  --nsamp 20000 \
  --val-nsamp 50000 \
  --val-seeds 1201,2303,3407,4513 \
  --selection-sigma 1 \
  --out results/square_model_selection
```

At each step the C++ selector constructs `stay/add/drop/swap` neighbors,
projects the current physical size law into each candidate support, optimizes
each candidate with the same budget, and evaluates held-out validation energy
only.  Candidates within one combined SEM of the numerical best are tied and
the documented simplicity rule selects among them.

`global-subsets` is also supported for exhaustive common-support searches.

No structure factor, magnetization, or other final observable enters model
selection.

## 8. Ordered-2D AF seed prescreen

Square:

```bash
/opt/local/bin/mpiexec -np 8 ./build/cpp/vmc_run prescreen-af square \
  --train-sizes 6,8,10 \
  --params-template 1.0,0.01,-0.01 \
  --candidates 0.5,1.0,1.5 \
  --seeds 1201,2303,3407,4513 \
  --nsamp 20000 \
  --out results/square_prescreen
```

Triangular:

```bash
/opt/local/bin/mpiexec -np 8 ./build/cpp/vmc_run prescreen-af triangular \
  --train-sizes 4,6,8 \
  --params-template 1.0,0.01,-0.01,-0.01,0.01 \
  --candidates 0.5,1.0,1.5 \
  --seeds 1201,2303,3407,4513 \
  --nsamp 20000 \
  --out results/triangular_prescreen
```

The implementation uses the training sizes only, common candidate seeds/budget,
and the paper-clean one-combined-SEM tie policy with preference for `m_AF=1.0`
when it is tied.

## 9. Fixed-parameter gradient probe without Python

The old gradient probe is reproduced by a one-iteration, zero-learning-rate
foundation job.  Repeat it with independent seeds:

```bash
for seed in 1201 2303 3407 4513; do
  /opt/local/bin/mpiexec -np 8 ./build/cpp/vmc_run foundation-optimize square \
    --sizes 6,8,10,12 \
    --bases 1 \
    --coeff '1.03;0.69;-0.52' \
    --basis-transform none \
    --niter 1 --eta 0 \
    --seed "$seed" \
    --nsamp 20000 \
    --initial-therm-sweeps 100 \
    --out "results/probe_${seed}"
done
```

Each output directory contains `sr_diagnostics.csv` and
`gradient_cosines.csv`.  No Python computation is needed.

## 10. Final expectation values: full observable path

After the variational law is frozen, use `evaluate` / `evaluate-law`.  These
modes calculate all quantities needed by the current scaling plots:

- energy and energy SEM;
- variance and V-score;
- `Mz2`;
- `S(Q)`;
- `S_tot^2`;
- acceptance and physical parameter values.

Example:

```bash
/opt/local/bin/mpiexec -np 16 ./build/cpp/vmc_run evaluate-law chain \
  --sizes 36,72,108,144,180,216 \
  --bases logL_over_L,invL \
  --coeff '0.97,-1.77;0,-0.30;0,-0.70' \
  --nsamp 100000 \
  --therm-sweeps 100 \
  --stride-sweeps 1 \
  --npairs all \
  --blocks 16 \
  --out results/chain_scaling.csv
```

`--npairs all` evaluates the full pair estimator for `S(Q)` / `S_tot^2`.
For very large systems, `--npairs K` uses sampled pairs instead.

## 11. Plotting: the only Python production step

```bash
$HOME/miniforge3/envs/ml/bin/python scripts/make_scaling_plots.py \
  chain results/chain_scaling.csv --out results/plots_chain
```

## 12. Exact 1D finite-size reference in C++

```bash
./build/cpp/vmc_run bethe-reference chain \
  --L-min 8 --L-max 256 --step 4 \
  --out references/chain_bethe_finite.csv
```

## 13. Validation status of this migration

The v3 migration was checked with:

- C++ CTest suite: 14/14 passed;
- Python golden regression subset: 29/29 passed;
- cross-language model/physics parity for chain, square, triangular;
- cross-language fixed-configuration `Mz2`, `S(Q)`, and `S_tot^2` parity;
- C++ foundation/orthonormal smoke tests for all three geometries;
- C++ automatic model-selection smoke test;
- C++ square AF-prescreen smoke test;
- C++ finite-size Bethe reference smoke test.

The integrated archive retains Python reference code solely for independent
regression/correctness checking.  The minimal production archive does not need
it for any Monte Carlo or optimization job.
