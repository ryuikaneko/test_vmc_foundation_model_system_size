# Current ansaetze and reproducible initialization seeds

This file records the canonical projection-free ansaetze used by the clean
chain / square / triangular code.  It separates **variational parameters** from
fixed structural choices so that later reproductions do not accidentally add
or remove degrees of freedom.

All wave functions are evaluated directly in the one-spin-per-site basis.  The
fermionic part is therefore a Gutzwiller-projected Pfaffian/BCS amplitude,
multiplied by a long-range spin Jastrow factor.  The triangular model also has
a Huse-Elser three-spin phase.

## Common schematic form

For a spin configuration `sigma`,

    Psi(sigma) = Pf[F_sigma] * exp( 1/2 s^T V s ) * phase(sigma)

where `F_sigma` is the selected antisymmetric Thouless kernel and `s_i = +/-1`.
The production code stores the Pfaffian as `(log|Pf|, unit phase)` rather than
as an absolute complex number.

There is no RBM, momentum projection, point-group projection, or explicit
spin projection in the current canonical code.

---

## 1D Heisenberg chain

### Variational parameters: 3

Parameter order in `chain/model.py`:

    (m_xy, delta3, gJ)

- `m_xy`: staggered XY antiferromagnetic mean field.  Internally the BdG is
  built in a z-staggered basis and rotated to the x/y spin basis.
- `delta3`: singlet pairing harmonic `Delta(k) ~ delta3 cos(3k)`.
- `gJ`: coefficient of the single long-range Jastrow kernel whose momentum
  behavior is `1/|2 sin(q/2)|`.

### Fixed structure

- nearest-neighbor spinon dispersion `xi_k = -2 cos(k)`;
- chemical potential `mu = 0`;
- tiny fixed onsite pairing regulator `d0 = 1e-7`;
- only the antiperiodic (`phi = pi`) twist is retained (`c0 = 0`), so the
  unused second BdG diagonalization is skipped;
- no additional pairing harmonics `d1,d2`.

### Paper-clean initialization

The primary paper benchmark does **not** initialize the chain from the old
large-L fitted law.  It uses the fixed weak-AF blind seed

    (m_xy, delta3, gJ) = (0.01, 0.01, -0.01)

at every training size.  This is the one-dimensional counterpart of the
predeclared initialization policy in `PAPER_PROTOCOL.md`.

Historical optimized chain values, including the old
`m_xy ~ 0.51 log(L)/L`, `delta3 ~ -0.30`, `gJ ~ -0.73/L` law and the rounded
finite-L seeds, are preserved in
`references/historical_reproduction_seeds.csv`.  They may be used for
reproduction or post-freeze comparison, but not to initialize the blind paper
benchmark.

---

## Square-lattice J1 Heisenberg model

### Variational parameters: 3

Parameter order in `square/model.py`:

    (m_xy, delta_d, gJ)

- `m_xy`: checkerboard `(pi,pi)` XY Neel mean field;
- `delta_d`: nearest-neighbor singlet `d_{x^2-y^2}` pairing;
- `gJ`: coefficient of one long-range Laplacian `lambda^{-1/2}` spin Jastrow.

The pairing convention in the current builder is `+delta_d/2` on x bonds and
`-delta_d/2` on y bonds.

### Fixed structure

- nearest-neighbor spinon hopping amplitude `t = 1` (matrix element `-1`);
- boundary twist fixed to `(1,-1)`;
- `Delta_s = 0` is removed from the parameterization;
- no staggered-flux parameter in the canonical J1 ansatz (the test showed no
  improvement, and it is gauge-redundant with the NN d-wave direction at half
  filling to a large extent);
- no RBM or projection.

### Paper-clean initialization

Square uses the ordered-2D AF prescreen shared with triangular.  The raw,
unoptimized candidates are

    (m_xy, delta_d, gJ) = (0.50, 0.01, -0.01)
                            (1.00, 0.01, -0.01)
                            (1.50, 0.01, -0.01)

They are compared on **training sizes only**, with identical MC seeds/budgets
and energy density as the only score.  A one-combined-SEM tie prefers
`m_xy=1.0`; otherwise the tied value closest to 1.0 is chosen.  See
`PAPER_PROTOCOL.md` and `references/paper_benchmark_seed_candidates.csv`.

The old `(1.03, 0.69, -0.52)` start is retained only in
`references/historical_reproduction_seeds.csv`.

---

## Triangular-lattice J1 Heisenberg model

### Variational parameters: 5

Parameter order in `triangular/model.py`:

    (m120, d1, d2, gJ, beta_HE)

- `m120`: coplanar 120-degree XY antiferromagnetic mean field;
- `d1,d2`: the two real components of the NN E2/d-wave singlet pairing;
- `gJ`: coefficient of one long-range graph-Laplacian `lambda^{-1/2}` Jastrow;
- `beta_HE`: Huse-Elser three-spin phase coefficient.

For the three positive NN bond directions, the pairing amplitudes are

    Delta_1 = d1
    Delta_2 = -d1/2 + sqrt(3) d2/2
    Delta_3 = -d1/2 - sqrt(3) d2/2

### Fixed structure

- NN hopping is the staggered pi/0-flux DSL pattern with unit hopping scale;
- the DSL mixing coefficient found in the earlier scan is fixed at
  `lambda_DSL = 1.00` and is **not** counted as a current variational parameter;
- the boundary twist used by the current builder is fixed;
- `Delta_s = 0`;
- the color-rotation-induced Sz=0 triplet parameter is discarded/fixed to 0;
- there is no external one-body three-color/Marshall-like phase;
- there is no color-parent mixing parameter in the current canonical state;
- no RBM or momentum/point-group projection.

### Paper-clean initialization

Triangular uses the **same ordered-2D AF-amplitude prescreen rule as square**.
The raw, unoptimized candidates are

    (m120, d1, d2, gJ, beta_HE)
      = (0.50, 0.01, -0.01, -0.01, 0.01)
        (1.00, 0.01, -0.01, -0.01, 0.01)
        (1.50, 0.01, -0.01, -0.01, 0.01)

The opposite small signs of `d1,d2` only avoid the special exactly symmetric
`d1=d2=0` point.  The AF candidate is chosen from training energy density only
with the same one-SEM tie rule used for square.  `lambda_DSL=1.00` remains a
fixed structural choice.

The older optimized start `(2.80,-0.36,0.20,-2.50,-0.12)` is preserved only
in `references/historical_reproduction_seeds.csv`; it is not a blind
paper-benchmark seed.

---

## Compact paper-clean initialization table

| model | trainable parameter count | parameter order | paper-clean initialization |
|---|---:|---|---|
| chain | 3 | `(m_xy, delta3, gJ)` | fixed `(0.01, 0.01, -0.01)` |
| square | 3 | `(m_xy, delta_d, gJ)` | AF prescreen `m_xy in {0.5,1.0,1.5}`, others `(0.01,-0.01)` |
| triangular | 5 | `(m120, d1, d2, gJ, beta_HE)` | AF prescreen `m120 in {0.5,1.0,1.5}`, others `(0.01,-0.01,-0.01,0.01)` |

Triangular additionally has the fixed structural choice `lambda_DSL=1.00`.
Historical optimized starts are deliberately excluded from this table.

## Suggested reproducibility practice

1. Record the git/archive hash or ZIP timestamp and the `paper-clean-v1` protocol ID.
2. Record `L`, random seed, thermalization, samples/chains and the exact
   parameter vector for every production run.
3. For triangular runs, explicitly record `lambda_DSL=1.00` even though it is
   fixed, because older Plan-6 data used uniform hopping.
4. Save raw size-law coefficients rather than only generated per-size parameters.
5. Record the blind seed-policy candidate and whether any historical reproduction
   seed was used (the primary benchmark requires that this be `no`).

## Exact BdG conventions

The exact matrix conventions and lattice-by-lattice BdG Hamiltonians used by
this package are recorded in [`BDG_HAMILTONIANS.md`](BDG_HAMILTONIANS.md).
