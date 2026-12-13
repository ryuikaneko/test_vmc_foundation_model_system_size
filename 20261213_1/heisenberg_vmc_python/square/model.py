"""Current reduced square ansatz: XY Neel + d_{x2-y2} singlet + one LR Jastrow.
No RBM, no momentum/point-group projection, no dummy arrays.
"""
from __future__ import annotations
import math
from functools import lru_cache
import numpy as np
from common.bdg import thouless_from_h_delta

PARAM_NAMES=('m_xy','delta_d','gJ')
MZ2_SCALE=1.0
F_PARAM_INDICES=(0,1)
JASTROW_PARAM_INDEX=2
PHASE_PARAM_INDEX=None
DEFAULT_TWIST=(1,-1)

def site(x,y,L): return (y%L)*L+(x%L)

@lru_cache(maxsize=None)
def geometry(L):
    b=[]
    for y in range(L):
        for x in range(L):
            i=site(x,y,L); b.append((i,site(x+1,y,L))); b.append((i,site(x,y+1,L)))
    return np.ascontiguousarray(np.asarray(b,np.int64))

def _seam(x,y,dx,dy,L,tw):
    s=1.0; xx=x+dx; yy=y+dy
    if xx<0 or xx>=L:s*=tw[0]
    if yy<0 or yy>=L:s*=tw[1]
    return s

def _add_hop(h,L,dx,dy,amp,tw):
    for y in range(L):
        for x in range(L):
            i=site(x,y,L);j=site(x+dx,y+dy,L);a=amp*_seam(x,y,dx,dy,L,tw)
            for sp in (0,1): h[2*i+sp,2*j+sp]+=a;h[2*j+sp,2*i+sp]+=a

def _add_pair(D,L,dx,dy,amp,tw):
    for y in range(L):
        for x in range(L):
            i=site(x,y,L);j=site(x+dx,y+dy,L);a=amp*_seam(x,y,dx,dy,L,tw)
            iu,idn=2*i,2*i+1;ju,jdn=2*j,2*j+1
            D[iu,jdn]+=a;D[jdn,iu]-=a;D[idn,ju]-=a;D[ju,idn]+=a

def _add_xy_af(h,L,m):
    for y in range(L):
        for x in range(L):
            i=site(x,y,L);eps=1.0 if ((x+y)&1)==0 else -1.0
            z=0.5*m*eps; h[2*i,2*i+1]+=z;h[2*i+1,2*i]+=z

@lru_cache(maxsize=None)
def _bdg_components(L,tw=DEFAULT_TWIST):
    """Static linear BdG components; cached once per size/boundary twist."""
    N=L*L;M=2*N
    h0=np.zeros((M,M),complex); hm=np.zeros((M,M),complex); Dd=np.zeros((M,M),complex)
    for dx,dy in ((1,0),(0,1)):_add_hop(h0,L,dx,dy,-1.0,tw)
    _add_xy_af(hm,L,1.0)
    _add_pair(Dd,L,1,0,0.5,tw);_add_pair(Dd,L,0,1,-0.5,tw)
    h0=0.5*(h0+h0.conj().T);hm=0.5*(hm+hm.conj().T);Dd=0.5*(Dd-Dd.T)
    return np.ascontiguousarray(h0),np.ascontiguousarray(hm),np.ascontiguousarray(Dd)

def build_F(L,m,dd,tw=DEFAULT_TWIST):
    N=L*L;M=2*N;h0,hm,Dd=_bdg_components(int(L),tuple(tw))
    h=h0+m*hm;D=dd*Dd
    return thouless_from_h_delta(h,D,solver='solve',rcond=1e-11)

@lru_cache(maxsize=None)
def jastrow_basis(L):
    c=np.zeros((L,L),float)
    q=2*np.pi*np.arange(L)/L
    lam=4-2*np.cos(q)[None,:]-2*np.cos(q)[:,None]
    mask=lam>1e-14;c[mask]=lam[mask]**-0.5
    kd=np.fft.ifft2(c).real
    x=np.tile(np.arange(L),L); y=np.repeat(np.arange(L),L)
    K=kd[(y[:,None]-y[None,:])%L,(x[:,None]-x[None,:])%L]
    K=K.copy();np.fill_diagonal(K,0);return np.ascontiguousarray(0.5*(K+K.T))

def build_state(L,params):
    m,dd,g=map(float,params);F=build_F(int(L),m,dd);V=np.ascontiguousarray(g*jastrow_basis(int(L)))
    b=geometry(int(L));J=np.ones(len(b),float);N=L*L
    eta=np.empty(N,float)
    for y in range(L):
        for x in range(L):eta[site(x,y,L)]=1.0 if ((x+y)&1)==0 else -1.0
    return F,V,b,J,eta,np.zeros(N,float),0.0

def n_sites(L): return int(L)*int(L)
