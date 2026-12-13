# BdG Hamiltonians used by the canonical ansaetze

This file records the exact BdG conventions implemented in the current clean
code.  The matrix convention is the authoritative one for reproduction.

## Common convention

For `N` lattice sites define the spin-orbital vector

    c = (c_{0 up}, c_{0 down}, c_{1 up}, c_{1 down}, ...)^T

with `M=2N` components, and the Nambu spinor

    Gamma = (c, c^dagger)^T.

The code diagonalizes

    H_BdG = [[ h,          Delta       ],
             [ Delta^dag, -h^T         ]]

where `h=h^dagger` and `Delta=-Delta^T`.

If the positive-energy BdG eigenvectors are written as columns of

    W = ( U )
        ( V ) ,

then the antisymmetric Thouless/Pfaffian kernel is constructed as

    F = (U^dagger)^(-1) (-V^dagger)

(with a pseudoinverse/SVD fallback when needed), followed by explicit
antisymmetrization.  The projected fermionic amplitude for a one-spin-per-site
configuration is the Pfaffian of the selected submatrix of `F`.

The spin Jastrow factor and, for the triangular model, the Huse-Elser phase are
outside this BdG Hamiltonian.

---

## 1D Heisenberg chain

### Variational BdG parameters

    (m_xy, delta3)

The Jastrow coefficient `gJ` is outside the BdG Hamiltonian.

The chain builder first constructs a staggered-z BdG Hamiltonian in momentum
space and then rotates every spinor by

    R = (1/sqrt(2)) [[ 1, -1 ],
                     [ 1,  1 ]]

so that the staggered z field becomes a staggered x/XY field.

Only the antiperiodic twist `phi=pi` is retained in the current canonical
ansatz, so

    k_n = (2 pi n + pi)/L.

### Normal block before the spin rotation

For each momentum,

    xi_k = -2 cos(k) - mu,      mu = 0.

The kinetic term is spin independent,

    h_0 = sum_{k,sigma} xi_k c^dagger_{k sigma} c_{k sigma}.

The staggered AF term couples `k` and `k+pi` with opposite signs for the two
spin species,

    h_AF = m_xy sum_k [
              c^dagger_{k up} c_{k+pi,up}
            - c^dagger_{k down} c_{k+pi,down}
            + h.c. ].

In real space before the rotation this equals `2 m_xy sum_i (-1)^i S_i^z`;
after the site-local spin rotation it becomes

    H_AF = 2 m_xy sum_i (-1)^i S_i^x.

Thus the chain parameter convention differs by a factor of two from the square
`m_xy` convention; the matrix elements above are the authoritative definition.

### Pairing block

The retained singlet harmonic is

    Delta(k) = d0 + delta3 cos(3k),

with the fixed regulator

    d0 = 1e-7.

The antisymmetric matrix elements are

    Delta_{k up, -k down} = +Delta(k),
    Delta_{-k down, k up} = -Delta(k).

The other harmonics `d1,d2` are fixed to zero.

### Explicit definition of `H_NN-hop`

With the hopping scale fixed to `t=1`, the chain kinetic Hamiltonian is

    H_NN-hop(chain) = - sum_{i=0}^{L-1} sum_sigma
                        eta_i [ c^dagger_{i sigma} c_{i+1,sigma} + h.c. ],

where `i+1` is understood modulo `L`.  For the canonical antiperiodic
boundary condition,

    eta_i = +1,   i=0,...,L-2,
    eta_{L-1} = -1.

Thus every internal bond has matrix element `-1`, while the boundary seam
`L-1 -> 0` has matrix element `+1`.  Fourier transforming this Hamiltonian
gives exactly

    xi_k = -2 cos(k),     k=(2 pi n + pi)/L.

Thus the canonical chain BdG state is schematically

    H_MF(chain) = H_NN-hop + H_stag-x(m_xy) + H_singlet[delta3 cos(3k)]

with antiperiodic boundary condition.

---

## Square-lattice J1 Heisenberg model

### Variational BdG parameters

    (m_xy, delta_d)

The Jastrow coefficient `gJ` is outside the BdG Hamiltonian.

Let

    epsilon_i = (-1)^(x_i+y_i).

The fixed boundary twist is `(1,-1)` in the two primitive directions.

### Normal block and explicit definition of `H_NN-hop`

With `t=1`,

    H_NN-hop(square) = - sum_{<ij>} sum_sigma
                         eta^BC_ij [ c^dagger_{i sigma} c_{j sigma} + h.c. ].

The sum runs once over the positive nearest-neighbor directions
`delta_x=(1,0)` and `delta_y=(0,1)`.  The boundary factor is

    eta^BC_ij = (twist_x)^(w_x) (twist_y)^(w_y),

where `w_x,w_y` are 0 or 1 according to whether the directed bond crosses the
corresponding periodic seam.  The canonical twist is

    (twist_x, twist_y) = (+1,-1).

Therefore x is periodic and y is antiperiodic: ordinary bonds have hopping
`-1`; a bond crossing only the y seam has hopping `+1`.  Equivalently, the
normal-block matrix element is

    h_{i sigma,j sigma} = - eta^BC_ij,

with the Hermitian conjugate included.

The onsite XY Neel field is

    h_{i up,i down}   = (m_xy/2) epsilon_i,
    h_{i down,i up}   = (m_xy/2) epsilon_i.

Equivalently, in operator language,

    H_AF = m_xy sum_i epsilon_i S_i^x.

### Pairing block

The nearest-neighbor singlet d-wave matrix elements are

    x bond:  a_ij = +delta_d/2,
    y bond:  a_ij = -delta_d/2,

and for each directed bond `i -> j`

    Delta_{i up,j down} = +a_ij,
    Delta_{i down,j up} = -a_ij,

with antisymmetry supplying the reverse matrix elements.

Hence

    H_MF(square) = H_NN-hop
                 + m_xy sum_i epsilon_i S_i^x
                 + H_singlet-d(delta_d).

`Delta_s` and the separate staggered-flux parameter are fixed to zero/absent
in the current canonical J1 ansatz.

---

## Triangular-lattice J1 Heisenberg model

### Variational BdG parameters

    (m120, d1, d2)

The Jastrow coefficient `gJ` and the Huse-Elser coefficient `beta_HE` are
outside the BdG Hamiltonian.

The current canonical state fixes the DSL hopping structure to the staggered
`pi/0`-flux pattern (`lambda_DSL=1`).  The three positive nearest-neighbor
bond directions are

    delta_1 = (1,0),
    delta_2 = (0,1),
    delta_3 = (1,-1).

### Normal block: explicit definition of `H_pi/0-flux DSL`

The hopping scale is fixed to `t=1`.  The DSL kinetic Hamiltonian is

    H_pi/0-flux-DSL = - sum_{i} sum_{a=1}^3 sum_sigma
                        eta^BC_{i,a} s_{i,a}
                        [ c^dagger_{i sigma} c_{i+delta_a,sigma} + h.c. ],

where the three positive triangular-lattice directions are

    delta_1=(1,0),  delta_2=(0,1),  delta_3=(1,-1).

For a directed nearest-neighbor bond `i=(x,y) -> j=i+delta_a`, define the gauge
sign `s_ij=s_{i,a}` by

    delta_1=(1,0):    s_ij = +1,

    delta_2=(0,1):    s_ij = -1  if x is even,
                              +1  if x is odd,

    delta_3=(1,-1):   s_ij = +1  if x is even,
                              -1  if x is odd.

The boundary factor is generated from the magnetic-cell winding numbers
`(w1,w2)` as

    eta^BC_ij = (-1)^(w1*tw1 + w2*tw2),

with the canonical choice

    (tw1,tw2) = (1,0).

Thus the first magnetic-cell primitive direction is antiperiodic and the
second is periodic.  The normal-block matrix element is exactly

    h_{i sigma,j sigma} = - eta^BC_ij s_ij.

For bonds not crossing a seam, this is simply `-s_ij`.  The gauge-invariant
product of the real hopping signs around elementary triangles alternates
between the two values corresponding to `pi` and `0` flux; this is the
staggered `pi/0` DSL pattern.  The gauge table above, rather than a verbal
flux label, is the authoritative reproduction convention.

### 120-degree AF field

Define

    phi_i = (2 pi/3) [(x_i-y_i) mod 3].

The onsite spin-flip matrix elements are

    h_{i up,i down} = (m120/2) exp(-i phi_i),
    h_{i down,i up} = (m120/2) exp(+i phi_i).

Equivalently,

    H_120 = m120 sum_i [ cos(phi_i) S_i^x + sin(phi_i) S_i^y ].

### E2 / d-wave singlet pairing

For the three positive bond directions the real singlet amplitudes are

    Delta_1 = d1,
    Delta_2 = -d1/2 + (sqrt(3)/2) d2,
    Delta_3 = -d1/2 - (sqrt(3)/2) d2.

For a bond `i -> j` with amplitude `a_ij=Delta_a`,

    Delta_{i up,j down} = +a_ij,
    Delta_{i down,j up} = -a_ij,

with antisymmetry for the reverse matrix elements.  The same fixed boundary
seam sign as in the hopping sector is applied.

Thus

    H_MF(triangular) = H_pi/0-flux-hop
                     + H_120(m120)
                     + H_E2-singlet(d1,d2).

The color-rotation-induced `S_z=0` triplet component was explicitly tested and
is fixed to zero in the canonical state.

### Terms outside BdG

The long-range Jastrow is

    exp[ (1/2) s^T (gJ K) s ],       s_i = +/-1,

where `K` is the graph-Laplacian `lambda^{-1/2}` kernel.

The Huse-Elser phase is

    exp[ i beta_HE X(sigma) ],

    X = sum_{(i,j,k)} gamma_ijk S_i^z S_j^z S_k^z,

with the dog-leg triplets and signs `gamma_ijk` generated by
`triangular.he_phase_data`.

---

## Reproduction summary

The BdG-trainable parameter counts are therefore

| model | BdG parameters | count |
|---|---|---:|
| chain | `(m_xy, delta3)` | 2 |
| square | `(m_xy, delta_d)` | 2 |
| triangular | `(m120, d1, d2)` | 3 |

The full variational counts including non-BdG factors remain

| model | full variational parameters | count |
|---|---|---:|
| chain | `(m_xy, delta3, gJ)` | 3 |
| square | `(m_xy, delta_d, gJ)` | 3 |
| triangular | `(m120, d1, d2, gJ, beta_HE)` | 5 |

For the triangular model, `lambda_DSL=1.00` is a fixed structural choice and is
not counted as a trainable parameter.
