from __future__ import annotations
import numpy as np
from functools import lru_cache
from .thouless import build_two_twist_F

PARAM_NAMES=('m_xy','delta3','gJ')
MZ2_SCALE=1.0
F_PARAM_INDICES=(0,1)
JASTROW_PARAM_INDEX=2
PHASE_PARAM_INDEX=None

@lru_cache(maxsize=None)
def bonds(L):
    return np.ascontiguousarray(np.array([(i,(i+1)%L) for i in range(L)],np.int64))

@lru_cache(maxsize=None)
def jastrow_basis(L):
    q=2*np.pi*np.arange(L)/L; x=2*np.abs(np.sin(q/2)); vq=np.zeros(L); vq[1:]=1/x[1:]
    vr=np.fft.ifft(vq).real; ii=np.arange(L); V=vr[(ii[:,None]-ii[None,:])%L]
    return np.ascontiguousarray(0.5*(V+V.T))

def build_state(L,params):
    mxy,d3,g=map(float,params)
    F=build_two_twist_F(int(L),0.0,0.0,-7.0,0.0,0.0,d3,mxy)
    F=np.ascontiguousarray(0.5*(F-F.T))
    V=np.ascontiguousarray(g*jastrow_basis(int(L)))
    b=bonds(int(L)); J=np.ones(len(b),float)
    eta=np.where((np.arange(L)&1)==0,1.0,-1.0)
    return F,V,b,J,eta,np.zeros(L,float),0.0

def n_sites(L): return int(L)
