#!/usr/bin/env python3
"""Self-contained microbenchmarks for the cleanup.

These are not end-to-end VMC speed claims.  They isolate two concrete changes:
(1) G=A^{-1}F_selected uses BLAS matrix multiplication rather than 3 loops;
(2) the reduced chain with c0=0 skips an unused phi=0 BdG diagonalization.
"""
import sys,time
from pathlib import Path
import numpy as np
from numba import njit
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import pfaffian as new
from chain import thouless
from chain.model import build_state as chain_state

@njit(cache=True)
def legacy_build_G(Ainv,F,orb):
    n=orb.size; m=F.shape[1]; G=np.empty((n,m),np.complex128)
    for i in range(n):
        for a in range(m):
            z=0.0+0.0j
            for j in range(n): z += Ainv[i,j]*F[orb[j],a]
            G[i,a]=z
    return G

def tm0(fn,nrep):
    t=time.perf_counter()
    for _ in range(nrep): fn()
    return (time.perf_counter()-t)/nrep

def old_chain_build(L,d3,m):
    d0=1e-7
    zpi=thouless.build_bdg_thouless_z(L,np.pi,0.0,m,d0,0.0,0.0,d3)
    z0=thouless.build_bdg_thouless_z(L,0.0,0.0,m,d0,0.0,0.0,d3)
    ov=np.vdot(zpi,z0)
    if abs(ov)>1e-14:z0*=np.exp(-1j*np.angle(ov))
    f=zpi+0.0*z0;f=.5*(f-f.T);f/=max(float(np.max(np.abs(f))),1e-14)
    return f

def main():
    rng=np.random.default_rng(0);n=64;m=128
    F=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m));F=np.ascontiguousarray(F-F.T)
    orb=np.arange(n,dtype=np.int64);A=new.build_selected_matrix(F,orb);Ai=np.linalg.inv(A)
    legacy_build_G(Ai,F,orb);new.build_G(Ai,F,orb)
    xo=legacy_build_G(Ai,F,orb);xn=new.build_G(Ai,F,orb)
    to=tm0(lambda:legacy_build_G(Ai,F,orb),20);tn=tm0(lambda:new.build_G(Ai,F,orb),20)
    print(f'build_G_max_abs_diff={np.max(np.abs(xo-xn)):.3e}')
    print(f'build_G_legacy_seconds={to:.8g}')
    print(f'build_G_clean_seconds={tn:.8g}')
    print(f'build_G_speedup={to/tn:.3f}x')
    L=48; d3=-.30; mxy=.10
    old_chain_build(L,d3,mxy);chain_state(L,[mxy,d3,-.05])
    to=tm0(lambda:old_chain_build(L,d3,mxy),3);tn=tm0(lambda:chain_state(L,[mxy,d3,-.05]),3)
    print(f'chain_L{L}_builder_legacy_seconds={to:.8g}')
    print(f'chain_L{L}_builder_clean_seconds={tn:.8g}')
    print(f'chain_L{L}_builder_speedup={to/tn:.3f}x')
if __name__=='__main__':main()
