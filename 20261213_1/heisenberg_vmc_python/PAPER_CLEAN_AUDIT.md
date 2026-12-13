# Paper-clean canonical audit

Protocol ID: `paper-clean-v1`  
Frozen: 2026-12-13

## Source package

The paper-clean archive was derived from:

```text
heisenberg_vmc_corrected_adaptive.zip
SHA256 b0fc8c178a24fe75cc1118c20fccb19753bb2098f31405464b626a3bd66f2891
```

## Python-code identity

No `.py` file was edited, added, removed, or renamed for this paper-clean
repackaging.  A sorted SHA256 manifest of every Python file was computed before
and after the protocol/document reorganization.

```text
SHA256(sorted Python-file hash manifest)
1bdcb925affa096d4642f47c5d0b0843c1483dc00bc194150a2b91efa5cd8c96
```

The before/after manifests are byte-for-byte identical.

This means the following are unchanged:

- chain/square/triangular model builders;
- common VMC sampler and Pfaffian code;
- single-size and shared SR implementation;
- adaptive finite differences and trust radius;
- size-law basis transforms;
- corrected automatic model-selection logic;
- test code.

## Regression test

Executed from the package root:

```text
pytest -q
.............................                                            [100%]
29 passed
```

## Paper-clean changes

Only documentation/reference/protocol organization changed:

- added `PAPER_PROTOCOL.md`;
- added `protocols/paper_benchmark_v1.json`;
- added `references/paper_benchmark_seed_candidates.csv`;
- changed `references/initial_parameter_seeds.csv` into a compatibility copy
  of the paper-clean seed-candidate table;
- moved old optimized starts into
  `references/historical_reproduction_seeds.csv`;
- added `references/SEED_POLICY.md`;
- rewrote `RUNNING.md` for blind paper usage;
- preserved old command examples in `HISTORICAL_REPRODUCTION.md`;
- updated README/ansatz/model-selection/adaptive-SR documentation to point to
  the paper protocol and distinguish method-development history from the
  primary benchmark.

## Seed fairness rule

Primary blind benchmark:

- chain: fixed `(0.01, 0.01, -0.01)`;
- square and triangular: identical ordered-2D AF prescreen
  `m_AF in {0.5,1.0,1.5}`;
- all non-AF starting parameters remain `O(10^-2)`;
- AF prescreen uses raw unoptimized states, training sizes only, equal MC
  budget/seeds, and energy density only;
- one-combined-SEM tie prefers `m_AF=1.0`.

Historical optimized seeds are reproduction-only and cannot initialize the
primary blind benchmark.

## Important provenance caveat

Several sizes used as test/diagnostic points during method development have
already been inspected.  `PAPER_PROTOCOL.md` lists them explicitly.  They are
not relabeled as pristine unseen tests.  A genuinely confirmatory rerun must
record fresh test sizes before evaluating them.

## Paper-protocol CLI smoke test

`select_foundation_model.py --dry-run` completed successfully for chain, square,
and triangular with the paper-clean train/validation splits and blind
initialization vectors.  The triangular dry-run also accepted the canonical
adaptive-FD/trust arguments.

## Legacy diagnostic wrapper caveat

`scripts/probe_foundation_gradients_hi.py` is an old convenience wrapper and
still contains a hard-coded historical square parameter vector.  It is left
unchanged to preserve Python-code identity and historical reproducibility.  It
is **not part of the paper-clean benchmark pipeline**.  Use
`scripts/probe_foundation_gradients.py` with explicit parameters for paper runs.

## Historical numbers that remain inside Python files

Because Python files are intentionally byte-identical to the source canonical
package, a grep will still find historical parameter vectors in two places:

- `scripts/probe_foundation_gradients_hi.py`: legacy convenience wrapper, not
  part of the paper pipeline;
- `tests/test_foundation_sr.py`: regression-test fixtures used to exercise the
  shared SR API.

Neither location defines a production optimizer default or a paper seed.
