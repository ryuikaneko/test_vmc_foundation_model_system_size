import numpy as np
from common.bdg import thouless_from_h_delta

def kgrid(L, phi):
    return (2 * np.pi * np.arange(L) + phi) / L

def neg_index(n, L, phi):
    shift = 0 if abs(phi) < 1e-12 else 1
    return (-n - shift) % L

def build_bdg_thouless_z(L, phi, mu, maf, d0, d1=0.0, d2=0.0, d3=0.0):
    k = kgrid(L, phi)
    M = 2 * L
    hk = np.zeros((M, M), np.complex128)
    Dk = np.zeros((M, M), np.complex128)
    xi = -2.0 * np.cos(k) - mu
    for n in range(L):
        hk[2*n, 2*n] = xi[n]
        hk[2*n+1, 2*n+1] = xi[n]
    for n in range(L // 2):
        q = n + L // 2
        hk[2*n, 2*q] += maf; hk[2*q, 2*n] += maf
        hk[2*n+1, 2*q+1] -= maf; hk[2*q+1, 2*n+1] -= maf
    Delta = d0 + d1*np.cos(k) + d2*np.cos(2*k) + d3*np.cos(3*k)
    for n in range(L):
        nb = neg_index(n, L, phi)
        a, b = 2*n, 2*nb+1
        Dk[a, b] += Delta[n]; Dk[b, a] -= Delta[n]
    Dk = 0.5 * (Dk - Dk.T)
    P = np.zeros((M, M), np.complex128)
    norm = 1 / np.sqrt(L)
    for i in range(L):
        for n in range(L):
            ph = np.exp(1j * k[n] * i) * norm
            P[2*i, 2*n] = ph; P[2*i+1, 2*n+1] = ph
    h = P @ hk @ P.conj().T
    D = P @ Dk @ P.T
    Zz = thouless_from_h_delta(h,D,solver='solve',rcond=1e-12,normalize=False)
    R2 = np.array([[1.0, -1.0], [1.0, 1.0]], np.complex128) / np.sqrt(2.0)
    R = np.zeros((M, M), np.complex128)
    for i in range(L):
        R[2*i:2*i+2, 2*i:2*i+2] = R2
    Z = R @ Zz @ R.T
    Z = 0.5 * (Z - Z.T)
    mx = np.max(np.abs(Z))
    if mx > 0:
        Z /= mx
    return np.ascontiguousarray(Z)

def build_two_twist_F(L, c0, mu, log10_d0, d1=0.0, d2=0.0, d3=0.0, maf=0.0):
    d0 = 10.0 ** float(log10_d0)
    Zpi = build_bdg_thouless_z(L, np.pi, mu, maf, d0, d1, d2, d3)
    # The current reduced chain ansatz has c0=0.  Avoid an entire second BdG
    # diagonalization in that overwhelmingly common path.
    if abs(c0) < 1e-15:
        return Zpi
    Z0 = build_bdg_thouless_z(L, 0.0, mu, maf, d0, d1, d2, d3)
    ov = np.vdot(Zpi, Z0)
    if abs(ov) > 1e-14:
        Z0 *= np.exp(-1j * np.angle(ov))
    F = Zpi + c0 * Z0
    F = 0.5 * (F - F.T)
    mx = np.max(np.abs(F))
    if mx > 0:
        F /= mx
    return np.ascontiguousarray(F)
