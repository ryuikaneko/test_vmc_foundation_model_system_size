# Foundation-SR refactor notes

This refactor moves model-independent foundation-model optimization code out of
`scripts/` and into `common/` while preserving the numerical algorithm and CLI.

## Shared code

- `common/foundation_sr.py`
  - parameter-wise train masks
  - coefficient naming
  - safe gradient cosine
  - multi-size coefficient-space SR step
  - per-size gradient/SR-contribution diagnostics
  - SR metric eigenvalue/condition diagnostics
- `common/size_law.py`
  - centralized `basis_vector(...)`
  - `AffineSizeLaw.values(...)` now uses the same basis evaluator as SR

## Thin front ends

- `scripts/optimize_foundation.py` now handles CLI, logging and checkpointing;
  the SR mathematics is delegated to `common.foundation_sr`.
- `scripts/probe_foundation_gradients.py` is now model agnostic and accepts
  `chain`, `square`, or `triangular` from the command line.
- `scripts/probe_foundation_gradients_hi.py` remains as a compatibility wrapper
  for the previous square high-stat probe.

## Compatibility and verification

- With no train mask, all coefficients remain trainable as before.
- Existing mask CLI options and output files are preserved.
- 16 pytest tests pass, including a common-path SR smoke test for all three
  models.
- A deterministic square one-iteration regression test produced byte-identical
  `history.csv`, `sr_diagnostics.csv`, `gradient_cosines.csv`, and
  `validation.csv` before and after the refactor.

## Automatic model-selection cleanup

Candidate coefficient construction, candidate identifiers, and normalized
selection-record creation now live in `common/model_selection.py`.  The selector
script retains only CLI/subprocess orchestration and output writing.  Forward
selection includes an equal-budget `stay` control at every step, and blind runs
can use a separate `--base-niter` constant-law burn-in.  Checkpoint pair-sampling
budgets are configurable separately from final observable measurements.

## 2026-12-12 model-selection fairness correction

Automatic model selection no longer requires a constant term.  Pure decaying
basis laws are valid candidates, and sparse parameter-wise orthonormalization is
support preserving.  See `CORRECTION_NOTES_2026-12-12.md`.
