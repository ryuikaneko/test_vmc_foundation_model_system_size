"""Numerically stable Pfaffian state for projection-free VMC.

Canonical convention: spin orbitals are site-major
(0 up, 0 down, 1 up, 1 down, ...).

The sampler stores (log|Pf|, phase(Pf)) instead of Pf itself.  Ratios are still
computed with the fast rank-4 update formula, because Metropolis and local
energies only require ratios.  The absolute Pfaffian is reconstructed only by
an explicit compatibility helper and never by the sampler.
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit

LOG_TINY = -745.0
LOG_HUGE = 709.0

@njit(cache=True)
def pfaffian_logphase(Ain, pivot_tol=1e-14):
    A = Ain.copy()
    n = A.shape[0]
    if n % 2:
        return -np.inf, 0.0 + 0.0j
    logabs = 0.0
    phase = 1.0 + 0.0j
    for k in range(0, n - 1, 2):
        piv = k + 1
        best = abs(A[k, piv])
        for j in range(k + 2, n):
            v = abs(A[k, j])
            if v > best:
                best = v; piv = j
        if best < pivot_tol or not np.isfinite(best):
            return -np.inf, 0.0 + 0.0j
        if piv != k + 1:
            for j in range(n):
                tmp = A[k + 1, j]; A[k + 1, j] = A[piv, j]; A[piv, j] = tmp
            for i in range(n):
                tmp = A[i, k + 1]; A[i, k + 1] = A[i, piv]; A[i, piv] = tmp
            phase = -phase
        a = A[k, k + 1]
        aa = abs(a)
        if aa < pivot_tol or not np.isfinite(aa):
            return -np.inf, 0.0 + 0.0j
        logabs += math.log(aa)
        phase *= a / aa
        for i in range(k + 2, n):
            for j in range(i + 1, n):
                A[i, j] -= (A[k, i] * A[k + 1, j] - A[k, j] * A[k + 1, i]) / a
                A[j, i] = -A[i, j]
    ap = abs(phase)
    if ap > 0.0:
        phase /= ap
    return logabs, phase

@njit(cache=True)
def pfaffian_elimination_compat(Ain):
    """Compatibility/testing helper. Do not use in production sampling."""
    la, ph = pfaffian_logphase(Ain)
    if not np.isfinite(la) or abs(ph) == 0.0:
        return 0.0 + 0.0j
    if la > LOG_HUGE:
        return np.inf * ph
    if la < LOG_TINY:
        return 0.0 + 0.0j
    return math.exp(la) * ph

@njit(cache=True)
def build_selected_matrix(F, orb):
    n = orb.size
    A = np.empty((n, n), dtype=np.complex128)
    for i in range(n):
        oi = orb[i]
        for j in range(n):
            A[i, j] = F[oi, orb[j]]
    return A

@njit(cache=True)
def build_G(Ainv, F, orb):
    """G=A^{-1} F[orb,:].  Explicit matmul is much faster than 3 nested loops."""
    S = np.empty((orb.size, F.shape[1]), np.complex128)
    for i in range(orb.size):
        for a in range(F.shape[1]):
            S[i, a] = F[orb[i], a]
    return Ainv @ S

@njit(cache=True)
def refresh_log_state(F, orb):
    A = build_selected_matrix(F, orb)
    logabs, phase = pfaffian_logphase(A)
    # The Markov chain should live on nonzero-Pfaffian configurations.  Still,
    # roundoff can make a selected matrix numerically singular; use a
    # Moore-Penrose fallback rather than crashing.  The sampler separately
    # rejects exactly zero-Pfaffian initial configurations.
    try:
        Ainv = np.linalg.inv(A)
    except Exception:
        Ainv = np.linalg.pinv(A)
    G = build_G(Ainv, F, orb)
    return logabs, phase, Ainv, G

@njit(cache=True)
def update_log_state(logabs, phase, ratio):
    ar = abs(ratio)
    if ar <= 0.0 or not np.isfinite(ar):
        return -np.inf, 0.0 + 0.0j
    logabs += math.log(ar)
    phase *= ratio / ar
    ap = abs(phase)
    if ap > 0.0:
        phase /= ap
    return logabs, phase

@njit(cache=True)
def init_orbitals(spins):
    n = spins.size
    orb = np.empty(n, np.int64)
    for i in range(n):
        orb[i] = 2*i + (0 if spins[i] > 0 else 1)
    return orb

@njit(cache=True)
def new_orbital_for_flipped_spin(site, spin):
    # spin is the OLD spin.  Flipped up -> down, flipped down -> up.
    return 2*site + (1 if spin > 0 else 0)

@njit(cache=True)
def pf_ratio_two_spin_flip(F, Ainv, G, orb, spins, p, q):
    n = orb.size
    newp = new_orbital_for_flipped_spin(p, spins[p])
    newq = new_orbital_for_flipped_spin(q, spins[q])
    val = F[newp, orb[p]]
    r1 = 0.0 + 0.0j
    for j in range(n):
        if j != p:
            r1 += F[newp, orb[j]] * Ainv[j, p]
    x = np.empty(n, np.complex128)
    for j in range(n):
        x[j] = -G[j, newp] - val * Ainv[j, p]
    x[p] += 1.0
    base = 0.0 + 0.0j; yc = 0.0 + 0.0j; yx = 0.0 + 0.0j
    for j in range(n):
        if j == q:
            y = 0.0 + 0.0j
        elif j == p:
            y = F[newq, newp]
        else:
            y = F[newq, orb[j]]
        base += y * Ainv[j, q]
        yc += y * Ainv[j, p]
        yx += y * x[j]
    return r1*base + yc*x[q] - yx*Ainv[q, p]

@njit(cache=True)
def _pf4(A):
    return A[0,1]*A[2,3] - A[0,2]*A[1,3] + A[0,3]*A[1,2]

@njit(cache=True)
def accept_two_spin_flip(F, Ainv, G, orb, spins, p, q):
    """Apply the rank-4 inverse/G update. Returns Pf(new)/Pf(old)."""
    n = orb.size; mfull = F.shape[0]
    oldp, oldq = orb[p], orb[q]
    newp = new_orbital_for_flipped_spin(p, spins[p])
    newq = new_orbital_for_flipped_spin(q, spins[q])
    B = np.zeros((n,4), np.complex128)
    for i in range(n):
        fi = orb[i]
        fi_new = newp if i == p else (newq if i == q else fi)
        B[i,0] = F[fi_new,newp] - F[fi,oldp]
        B[i,1] = F[fi_new,newq] - F[fi,oldq]
    B[p,2] = 1.0; B[q,3] = 1.0
    w01 = -F[newp,newq] + F[oldp,oldq]
    Cinv = np.zeros((4,4), np.complex128)
    Cinv[0,1]=w01; Cinv[1,0]=-w01
    Cinv[0,2]=-1.0; Cinv[2,0]=1.0
    Cinv[1,3]=-1.0; Cinv[3,1]=1.0
    X = Ainv @ B
    K = Cinv.copy()
    for a in range(4):
        for b in range(4):
            z = 0.0 + 0.0j
            for i in range(n): z += B[i,a]*X[i,b]
            K[a,b] += z
    ratio = _pf4(K) / _pf4(Cinv)
    Kinv = np.linalg.inv(K)
    YR = np.zeros((4,mfull), np.complex128)
    for a in range(4):
        for col in range(mfull):
            z = 0.0 + 0.0j
            for i in range(n): z += B[i,a]*G[i,col]
            YR[a,col] = z
    Hsmall = YR.copy()
    for a in range(4):
        yp=-X[p,a]; yq=-X[q,a]
        for col in range(mfull):
            Hsmall[a,col] += yp*(F[newp,col]-F[oldp,col]) + yq*(F[newq,col]-F[oldq,col])
    Tsmall = Kinv @ Hsmall
    for i in range(n):
        aip, aiq = Ainv[i,p], Ainv[i,q]
        for col in range(mfull):
            corr = aip*(F[newp,col]-F[oldp,col]) + aiq*(F[newq,col]-F[oldq,col])
            for a in range(4): corr -= X[i,a]*Tsmall[a,col]
            G[i,col] += corr
    Z = X @ Kinv
    for i in range(n):
        for j in range(n):
            corr = 0.0 + 0.0j
            for a in range(4): corr += Z[i,a]*X[j,a]
            Ainv[i,j] += corr
    for i in range(n):
        Ainv[i,i] = 0.0 + 0.0j
        for j in range(i+1,n):
            v = 0.5*(Ainv[i,j]-Ainv[j,i])
            Ainv[i,j]=v; Ainv[j,i]=-v
    orb[p]=newp; orb[q]=newq
    return ratio

@njit(cache=True)
def log_derivative_dF(Ainv, orb, dF):
    """d log Pf(A) = 1/2 Tr(A^{-1} dA), for one dF matrix."""
    z = 0.0 + 0.0j
    n = orb.size
    for i in range(n):
        oi = orb[i]
        for j in range(n):
            z += Ainv[j,i] * dF[oi,orb[j]]
    return 0.5*z

@njit(cache=True)
def config_logphase(F, spins):
    orb = init_orbitals(spins)
    A = build_selected_matrix(F, orb)
    return pfaffian_logphase(A)

@njit(cache=True)
def batch_logphase(F, configs):
    ncfg = configs.shape[0]
    la = np.empty(ncfg, np.float64)
    ph = np.empty(ncfg, np.complex128)
    for k in range(ncfg):
        la[k], ph[k] = config_logphase(F, configs[k])
    return la, ph

@njit(cache=True)
def relative_amplitude(logabs_num, phase_num, logabs_den, phase_den):
    if abs(phase_num)==0.0 or abs(phase_den)==0.0:
        return 0.0 + 0.0j
    d = logabs_num-logabs_den
    if d > LOG_HUGE: d = LOG_HUGE
    if d < LOG_TINY: return 0.0 + 0.0j
    return math.exp(d) * phase_num / phase_den
