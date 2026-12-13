from __future__ import annotations
import numpy as np
from numba import njit

@njit(cache=True)
def field(V, spins):
    return V @ spins.astype(np.float64)

@njit(cache=True)
def delta_two_flip(V, h, spins, p, q):
    dsp=-2.0*spins[p]; dsq=-2.0*spins[q]
    return (dsp*h[p]+dsq*h[q]+0.5*dsp*dsp*V[p,p]+0.5*dsq*dsq*V[q,q]+dsp*dsq*V[p,q])

@njit(cache=True)
def accept_two_flip(V, h, spins, p, q):
    dsp=-2.0*spins[p]; dsq=-2.0*spins[q]
    for i in range(spins.size):
        h[i] += V[i,p]*dsp + V[i,q]*dsq

def spectral_laplacian_jastrow(adjacency, power=-0.5):
    A=np.asarray(adjacency,float)
    L=np.diag(A.sum(1))-A
    ev,U=np.linalg.eigh(L); c=np.zeros_like(ev); mask=ev>1e-11
    c[mask]=ev[mask]**power
    K=(U*c)@U.T; np.fill_diagonal(K,0.0)
    return np.ascontiguousarray(0.5*(K+K.T))
