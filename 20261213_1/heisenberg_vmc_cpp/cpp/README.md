# C++17 / MPI VMC backend

This directory is the production computation backend.  Model construction,
Monte Carlo sampling, SR, foundation size laws, numerical basis
orthonormalization, automatic size-law model selection, held-out validation,
final observable evaluation, and finite-size 1D Bethe references are available
in C++.

Python is not required for production computation.  It is retained in the full
repository as an independent golden reference and for plotting.

## Main executable

`vmc_run` supports:

- `optimize` — single-size energy/SR optimization;
- `foundation-optimize` — shared size-law SR;
- `model-select` — global-subset or parameter-wise stepwise size-law selection;
- `prescreen-af` — square/triangular blind AF seed prescreen;
- `evaluate` — final one-size full observables;
- `evaluate-law` — final full observables for a frozen size law;
- `bethe-reference` — exact finite-size chain reference.

During optimization/model selection, `S(Q)`, `Mz2`, and `S_tot^2` are not
computed.  Final evaluation computes all of them.

## Shared foundation layer

The foundation layer is model-independent and implements:

- named raw bases `1`, `invL`, `invL2`, `invN`, `logL_over_L`, `invLogL`;
- per-parameter train masks;
- `none`, `center-normalize`, and support-preserving `orthonormal` transforms;
- raw/internal coefficient conversion;
- least-squares projection between candidate supports;
- global subsets and parameter-wise `stay/add/drop/swap` candidates;
- equal-size streaming SR;
- adaptive FD and physical trust-radius safeguards;
- held-out validation energy and one-SEM simplicity selection.

Only the physics builder is model-specific:

- chain `(m_xy, delta3, gJ)`;
- square `(m_xy, delta_d, gJ)`;
- triangular `(m120, d1, d2, gJ, beta_HE)`.

## Build

Production (no Python required):

```bash
cmake -S . -B build \
  -DVMC_ENABLE_MPI=ON \
  -DVMC_REQUIRE_MPI=ON \
  -DVMC_BUILD_CROSS_LANGUAGE_TESTS=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Development with Python golden tests:

```bash
cmake -S . -B build \
  -DPython3_EXECUTABLE="$HOME/miniforge3/envs/ml/bin/python" \
  -DVMC_ENABLE_MPI=ON \
  -DVMC_BUILD_CROSS_LANGUAGE_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Use the MPI launcher from the same implementation CMake linked.  In particular,
do not launch a MacPorts/OpenMPI-linked executable with a Conda MPICH/Hydra
`mpirun`.

For examples and the old-Python-to-new-C++ command map, see
`../CPP_ALL_COMPUTE_WORKFLOW.md`.
