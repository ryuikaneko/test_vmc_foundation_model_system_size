# Heisenberg VMC: C++ compute + Python plot production package

This is the minimal production package.

**Every scientific computation is C++17/MPI:** model construction, VMC,
single-size SR, foundation SR, basis orthonormalization, automatic size-law
model selection, held-out validation, square/triangular AF prescreening, final
full-observable expectation values, and the 1D finite-size Bethe reference.

The only Python production program included is
`scripts/make_scaling_plots.py`.

Build on an MPI machine:

```bash
cmake -S . -B build \
  -DVMC_ENABLE_MPI=ON \
  -DVMC_REQUIRE_MPI=ON \
  -DVMC_BUILD_CROSS_LANGUAGE_TESTS=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Then use `build/cpp/vmc_run`.  See `CPP_ALL_COMPUTE_WORKFLOW.md` for the full
command map and examples.

If CMake links MacPorts OpenMPI on macOS, launch with the matching MacPorts
`mpiexec` (for example `/opt/local/bin/mpiexec`), not Conda MPICH/Hydra.
