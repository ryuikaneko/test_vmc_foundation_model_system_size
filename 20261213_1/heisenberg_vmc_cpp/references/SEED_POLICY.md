# Seed files: paper benchmark vs historical reproduction

This directory intentionally separates two different roles that were mixed in
older snapshots of the project.

## `paper_benchmark_seed_candidates.csv`

This is the **paper-clean blind initialization policy**.  These values are not
fits to previously optimized finite-size parameters.

- Chain: one fixed weak-AF seed, `(0.01, 0.01, -0.01)`.
- Square and triangular: the same ordered-2D AF prescreen grid
  `m_AF in {0.5, 1.0, 1.5}` with all non-AF parameters at `O(10^-2)`.
- The 2D AF prescreen uses **training sizes only**, the same Monte Carlo budget
  and random seeds for every candidate, and **energy density only**.
- If candidates are statistically tied within one combined SEM, prefer
  `m_AF=1.0`; otherwise prefer the tied value closest to 1.0, then the smaller
  AF value.  Validation/test sizes and observables are forbidden at this stage.

`initial_parameter_seeds.csv` is an exact compatibility copy of this paper
benchmark file.  It no longer contains historical optimized seeds.

## `historical_reproduction_seeds.csv`

This file preserves the old optimized/reproduction starts such as
`(1.03,0.69,-0.52)` for square and
`(2.80,-0.36,0.20,-2.50,-0.12)` for triangular.  They are useful for
reproducing historical runs, but they are **not allowed as blind benchmark
initialization** in the paper-clean protocol.

The distinction is methodological, not physical: the production code never
selects a seed internally.  A run is paper-clean only if its run manifest
records which seed policy was used.
