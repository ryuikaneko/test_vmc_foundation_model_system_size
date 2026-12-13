"""Shared BdG -> Thouless/Pfaffian kernel conversion.

Lattice modules only construct the normal block h and antisymmetric pairing
block Delta.  This file owns the duplicated diagonalization and stable linear
solve used by chain, square and triangular models.
"""
from __future__ import annotations
import numpy as np

def thouless_from_h_delta(h, delta, *, solver='solve', rcond=1e-11, normalize=True):
    h=np.asarray(h,np.complex128); delta=np.asarray(delta,np.complex128)
    h=0.5*(h+h.conj().T); delta=0.5*(delta-delta.T)
    M=h.shape[0]
    HB=np.empty((2*M,2*M),np.complex128)
    HB[:M,:M]=h; HB[:M,M:]=delta
    HB[M:,:M]=delta.conj().T; HB[M:,M:]=-h.T
    HB=0.5*(HB+HB.conj().T)
    ew,ev=np.linalg.eigh(HB)
    W=ev[:,np.argsort(ew)[M:]]
    U=W[:M,:]; V=W[M:,:]
    A=U.conj().T; B=-V.conj().T
    if solver=='svd':
        uu,ss,vh=np.linalg.svd(A,full_matrices=False)
        si=np.zeros_like(ss)
        if ss.size:
            mask=ss>float(rcond)*ss[0]; si[mask]=1.0/ss[mask]
        Z=(vh.conj().T*si)@uu.conj().T@B
    elif solver=='solve':
        try: Z=np.linalg.solve(A,B)
        except np.linalg.LinAlgError: Z=np.linalg.pinv(A,rcond=float(rcond))@B
    else:
        raise ValueError("solver must be 'solve' or 'svd'")
    Z=0.5*(Z-Z.T)
    if normalize:
        sc=max(float(np.max(np.abs(Z))),1e-14); Z=Z/sc
    return np.ascontiguousarray(Z)
