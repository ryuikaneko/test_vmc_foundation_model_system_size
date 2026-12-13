# C++ production workflow

Production calculations now use `build/cpp/vmc_run` for everything except
figure generation.  See `CPP_ALL_COMPUTE_WORKFLOW.md` for the complete command
reference.

## Production modes

| mode | purpose | expensive final observables during run? |
|---|---|---|
| `optimize` | one-size SR | no |
| `foundation-optimize` | shared size-law SR | no |
| `model-select` | automatic size-law selection using held-out energy | no |
| `prescreen-af` | ordered-2D AF blind-seed prescreen | no |
| `evaluate` | final one-size expectations | yes |
| `evaluate-law` | final expectations for a frozen size law | yes |
| `bethe-reference` | exact finite-size 1D reference | n/a |

Optimization/model-selection modes calculate energy/SR quantities only.
`evaluate` and `evaluate-law` calculate energy, V-score, `Mz2`, `S(Q)`, and
`S_tot^2` and write plot-ready CSV files.

Basis orthonormalization, sparse support masks, candidate projection,
parameter-wise add/drop/swap model selection, adaptive finite differences,
trust-radius stabilization, validation-energy selection, and the one-SEM
simplicity rule are implemented in the common C++ foundation layer and are
shared by chain, square, and triangular models.

Python is required in production only for `scripts/make_scaling_plots.py`.
The full source archive keeps the Python implementation as an independent
golden reference for cross-language tests; the minimal production archive does
not depend on it for computation.
