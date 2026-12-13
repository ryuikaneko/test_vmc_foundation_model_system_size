# Reference data and observable conventions

## Initialization/reference-file policy

Paper-facing blind initialization is defined by
`paper_benchmark_seed_candidates.csv` and `../PAPER_PROTOCOL.md`.
`initial_parameter_seeds.csv` is a compatibility copy of the same paper-clean
seed table.  Optimized historical starts have been moved to
`historical_reproduction_seeds.csv` and must not be used as primary blind
benchmark seeds.  See `SEED_POLICY.md`.

This directory contains only benchmark data actually used by the plotting
script.  Different cluster families are not silently treated as identical.

## Chain

`chain_exact_finite.csv` contains exact-diagonalization values generated for
periodic even chains `L=8,12,16,20` in the `S^z=0` sector.

- thermodynamic energy: `1/4 - ln 2`.
- Affleck's exact asymptotic component correlator is
  `<S^a_0 S^b_r> ~ (-1)^r delta_ab sqrt(ln r)/[(2 pi)^(3/2) r]`.
  Summing the three spin components and integrating the staggered `1/r`
  correlation gives the plotted vector-structure-factor coefficient
  `4/(2*pi)^(3/2) = 0.2539745437...` for
  `S(pi)/(ln L)^(3/2)`.

Source: I. Affleck, *Exact Correlation Amplitude for the S=1/2 Heisenberg
Antiferromagnetic Chain*, J. Phys. A 31 (1998), arXiv:cond-mat/9802045.

## Square

`square_sandvik_2026_periodic.csv` transcribes the periodic `L x L`, `L=6..96`
SSE data from Table I of A. W. Sandvik, *High-precision ground state parameters
of the two-dimensional spin-1/2 Heisenberg model on the square lattice*, 2026,
arXiv:2601.20189v2.

The paper defines

- `m_s^z = (1/N) sum_i (-1)^(x_i+y_i) S_i^z`,
- `m_s^2 = 3 <(m_s^z)^2>`.

This code uses `sp_i = 2 S_i^z` and

`Mz2_code = <[(1/N) sum_i (-1)^(x_i+y_i) sp_i]^2>
          = 4 <(m_s^z)^2>
          = (4/3) m_s^2`.

The plotting convention is now `3<M_z^2>` normalized by the classical
spin length `S=1/2`.  Since `Mz2_code=4<(m_s^z)^2>`, the plotted VMC
quantity is `3*Mz2_code`.  Sandvik tabulates `m_s^2=3<(m_s^z)^2>`, so
the literature points on the same axis are `4*m_s^2`.  The TL value is
therefore `4*(0.307447)^2 = 0.378094631236...`; its square root is the
ordered moment divided by the classical value.

The energy reference curve uses the published leading form
`e(L)=e0-e3/L^3+e4/L^4+...`, with `e0=-0.669441857`, `e3=2.38493`,
`e4=3.8058`.  The magnetic reference guide uses the published leading
`m_s^2 + a/L + log-corrected/L^2` structure with the published TL intercept;
it is a visual guide, not a refit used to quote a new benchmark.

`square_exact_L4.csv` is an internal exact diagonalization check in the same
observable convention.

## Triangular

`triangular_finite_energy.csv` intentionally tags cluster families.

- `N=12`, exact: current `N=3L^2` magnetic-torus family.
- `N=48,108`, GFMC+SR: Capriotti/Sorella finite-size magnetic clusters,
  energies `-0.5541(1)` and `-0.5482(1)`.
- `N=36`, exact literature torus: a different finite cluster.
- `N=324,576,900,1764`, ViT-NQS: ordinary `L x L` triangular tori from the
  2026 transformer work.

The plotting code puts all of them on the natural ordered-2D variable
`N^-3/2`, but **does not fit one line across different cluster families**.

`triangular_capriotti1999_sr.csv` contains the older SR(p=7) finite-size
energy, `S_tot^2`, and `m_dagger^2` values.  Capriotti et al. plot this squared
120-degree order parameter against `N^-1/2`; their thermodynamic result is
`m_dagger=0.41(2)`.

### Triangular `3<M_z^2>` convention and literature overlay

The canonical magnetic plot is `three_Mz2_scaling.png`.  It uses a single
classical-normalized squared order parameter:

`3<M_z^2> / S^2`, with `S=1/2`, and with both `+Q` and `-Q` Bragg peaks counted.

For the current triangular sampler, the stored `Mz2` is built from the complex
`+Q` diagonal Fourier amplitude using `sp=2 S^z` and therefore already contains
the two spatial cosine/sine quadratures.  The plotted quantity is

`three_Mz2 = (3/2) * Mz2_stored`.

For an SU(2)-symmetric finite-size state this is the same classical-normalized
squared vector order parameter used for literature comparisons.  For our
explicitly symmetry-broken variational states it remains a well-defined
`3<M_z^2>` diagnostic, but equality to the full vector order is not assumed.

`triangular_three_Mz2_literature.csv` contains the literature points used by the
plot:

- Capriotti--Trumper--Sorella GFMC+SR finite-size `m_dagger^2` values at
  `N=12,36,48,108`, plus their published TL `m_dagger=0.41(2)`.
- The exact `N=36` Table-II value `m_dagger^2=0.7394`.
- White--Chernyshev DMRG TL `M=0.205(15)`, entered as
  `(M/(1/2))^2=0.1681(246)`.
- Viteritti et al. define `M^2(L)=C(Q)/L^2` at a single ordering wavevector
  `Q=(4 pi/3,0)` and print `M0=0.148(1)`.  To count both degenerate `+Q` and
  `-Q` Bragg peaks, the amplitude is multiplied by `sqrt(2)`.  On the present
  classical-normalized squared axis this is
  `3Mz2 = 8*M_oneQ^2`; the corrected TL point is `0.175232(2368)`.
- Viteritti finite-size magnetizations are not tabulated numerically in the
  manuscript.  The `L=18,24,30,42` rows in the CSV are therefore explicitly
  marked `digitized_from_Fig3_then_corrected`; they are approximate readings
  from Fig. 3a followed by the same factor-of-two correction in the squared
  quantity.  They are plotted with open markers and are not treated as exact
  tabulated numbers.

The uncorrected one-`Q` Viteritti value is kept only as provenance in the CSV;
it is not plotted as if it were the physical two-Bragg-peak ordered moment.

Sources:

- L. Capriotti, A. E. Trumper, S. Sorella, Phys. Rev. Lett. 82, 3899 (1999),
  arXiv:cond-mat/9901068.
- S. R. White and A. L. Chernyshev, Phys. Rev. Lett. 99, 127004 (2007),
  arXiv:0705.2746.
- L. L. Viteritti, R. Rende, S. Sachdev, G. Carleo, arXiv:2602.02665 (2026),
  Fig. 3 and the definition `M^2(L)=C(Q)/L^2`.

`triangular_finite_energy.csv` and `triangular_thermodynamic.csv` remain the
energy references; magnetic and energy conventions are kept separate.

## Chain finite-size Bethe ansatz

`chain_bethe_finite.csv` contains exact finite-size ground-state energies from
the periodic spin-1/2 XXX Bethe equations, generated by
`scripts/generate_bethe_chain_reference.py`.  The solver is implemented in
`chain/bethe.py` and uses damped Newton iteration with the analytic Gaudin
matrix.  The default checked-in table covers `L=8,12,...,256`; the script can
generate other even sizes (e.g. use `--step 2`).

The Bethe table provides **energy only**.  Equal-time `S(pi)` and `Mz2` require
nontrivial correlation-function/form-factor machinery and are not fabricated
from the energy roots.  For those observables the project keeps the small-L ED
points plus the Affleck asymptotic reference.
