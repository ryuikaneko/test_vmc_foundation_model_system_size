# Migration notes from the historical v5/reduced scripts

Use the clean project as the base for new calculations.  Keep the old project
only to reproduce old result files.

## API replacement

Old-style calls passed combinations of model objects, RBM arrays, symmetry
permutations and projection weights.  The clean API is simply:

```python
F, V, bonds, J, order_cos, order_sin, beta = model.build_state(L, params)
```

and

```python
from common.runner import evaluate_chains
result = evaluate_chains('square', L, params, seeds=(11,23,37,51))
```

No caller should construct an empty RBM or identity symmetry projector.

## Parameter providers

A direct-size optimization and a future foundation model differ only in the
provider:

```python
DirectParameters(x)
AffineSizeLaw(coeff, bases)
```

Both feed the same `evaluate_provider()` / `evaluate_sizes()` functions.
A neural foundation model can later implement the same one-method interface:
`provider.values(L, N) -> parameter vector` without changing physics code.

## Adding J1-J2 later

`common.vmc.local_energy()` already consumes a bond list plus one coupling per
bond.  A J1-J2 extension should therefore add J2 bonds and corresponding `J`
entries in the lattice model rather than fork the sampler.
