"""Current best triangular J2=0 ansatz.
Staggered pi/0-flux NN hopping + 120-degree AF + two d-wave components +
one LR Jastrow + Huse-Elser three-spin phase.  No triplet, RBM or projection.
"""
from __future__ import annotations
import math
from functools import lru_cache
import numpy as np
from common.bdg import thouless_from_h_delta

PARAM_NAMES=('m120','d1','d2','gJ','beta_HE')
MZ2_SCALE=4.0
F_PARAM_INDICES=(0,1,2)
JASTROW_PARAM_INDEX=3
PHASE_PARAM_INDEX=4
A1=(1,1);A2=(2,-1);BASIS=((0,0),(1,0),(0,1));NN_POS=((1,0),(0,1),(1,-1))
DIRS=((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1))

def coord_to_cell(x,y,L):
    a=(int(x)-int(y))%3;bx,by=BASIS[a];xp=int(x)-bx;yp=int(y)-by;n=(xp-yp)//3;m=(xp+2*yp)//3
    return m%L,n%L,a

def index_of_coord(x,y,L):
    m,n,a=coord_to_cell(x,y,L);return (m*L+n)*3+a

@lru_cache(maxsize=None)
def geometry(L):
    N=3*L*L;coords=np.empty((N,2),np.int64);q3=np.empty(N,np.int64)
    for m in range(L):
        for n in range(L):
            Rx=m*A1[0]+n*A2[0];Ry=m*A1[1]+n*A2[1]
            for a,(bx,by) in enumerate(BASIS):
                i=(m*L+n)*3+a;coords[i]=(Rx+bx,Ry+by);q3[i]=a
    bonds=[]
    for i,(x,y) in enumerate(coords):
        for dx,dy in NN_POS:
            j=index_of_coord(x+dx,y+dy,L)
            if i!=j:bonds.append((min(i,j),max(i,j)))
    return np.ascontiguousarray(coords),np.ascontiguousarray(np.asarray(sorted(set(bonds)),np.int64)),np.ascontiguousarray(q3)

def _raw_cell(x,y):
    a=(int(x)-int(y))%3;bx,by=BASIS[a];xp=int(x)-bx;yp=int(y)-by;n=(xp-yp)//3;m=(xp+2*yp)//3;return m,n,a

def _target(x,y,L):
    m,n,a=_raw_cell(x,y);mm=m%L;nn=n%L;w1=(m-mm)//L;w2=(n-nn)//L;return (mm*L+nn)*3+a,w1,w2

def _phase_wrap(w1,w2,tw):return -1.0 if ((w1*tw[0]+w2*tw[1])&1) else 1.0

def dsl_sign(x,y,dx,dy):
    if (dx,dy)==(1,0):return 1.0
    if (dx,dy)==(0,1):return -1.0 if (int(x)%2==0) else 1.0
    if (dx,dy)==(1,-1):return 1.0 if (int(x)%2==0) else -1.0
    raise ValueError

def _add_hop(h,coords,L,tw=(1,0)):
    for i,(x,y) in enumerate(coords):
        for dx,dy in NN_POS:
            j,w1,w2=_target(int(x)+dx,int(y)+dy,L);a=-dsl_sign(x,y,dx,dy)*_phase_wrap(w1,w2,tw)
            for sp in (0,1):h[2*i+sp,2*j+sp]+=a;h[2*j+sp,2*i+sp]+=a

def _add_af(h,coords,m):
    for i,(x,y) in enumerate(coords):
        phi=2*np.pi*((int(x)-int(y))%3)/3.;z=.5*m*np.exp(-1j*phi);h[2*i,2*i+1]+=z;h[2*i+1,2*i]+=np.conjugate(z)

def _add_pair(D,i,j,a):
    iu,idn=2*i,2*i+1;ju,jdn=2*j,2*j+1
    D[iu,jdn]+=a;D[jdn,iu]-=a;D[idn,ju]-=a;D[ju,idn]+=a

def _add_pairing(D,coords,L,d1,d2,tw=(1,0)):
    rt3=math.sqrt(3.);amps=(d1,-.5*d1+.5*rt3*d2,-.5*d1-.5*rt3*d2)
    for i,(x,y) in enumerate(coords):
        for (dx,dy),a in zip(NN_POS,amps):
            j,w1,w2=_target(int(x)+dx,int(y)+dy,L);_add_pair(D,i,j,a*_phase_wrap(w1,w2,tw))

@lru_cache(maxsize=None)
def _bdg_components(L):
    """Cache static pi-flux hopping, 120-AF and the two d-wave basis matrices."""
    coords,_,_=geometry(L);N=len(coords);M=2*N
    h0=np.zeros((M,M),complex);hm=np.zeros((M,M),complex)
    D1=np.zeros((M,M),complex);D2=np.zeros((M,M),complex)
    _add_hop(h0,coords,L);_add_af(hm,coords,1.0)
    _add_pairing(D1,coords,L,1.0,0.0);_add_pairing(D2,coords,L,0.0,1.0)
    h0=0.5*(h0+h0.conj().T);hm=0.5*(hm+hm.conj().T)
    D1=0.5*(D1-D1.T);D2=0.5*(D2-D2.T)
    return tuple(np.ascontiguousarray(x) for x in (h0,hm,D1,D2))

def build_F(L,m,d1,d2):
    N=3*L*L;M=2*N;h0,hm,D1,D2=_bdg_components(int(L))
    h=h0+m*hm;D=d1*D1+d2*D2
    return thouless_from_h_delta(h,D,solver='svd',rcond=1e-10)

@lru_cache(maxsize=None)
def jastrow_basis(L):
    _,b,_=geometry(L);N=3*L*L;A=np.zeros((N,N),float)
    for i,j in b:A[i,j]=A[j,i]=1.0
    Lap=np.diag(A.sum(1))-A;ev,U=np.linalg.eigh(Lap);c=np.zeros_like(ev);mask=ev>1e-11;c[mask]=ev[mask]**-0.5
    K=(U*c)@U.T;np.fill_diagonal(K,0);return np.ascontiguousarray(0.5*(K+K.T))

@lru_cache(maxsize=None)
def he_phase_data(L):
    coords,_,_=geometry(L);acc={}
    for j,(x,y) in enumerate(coords):
        x=int(x);y=int(y)
        for d in range(6):
            dx1,dy1=DIRS[d];dx2,dy2=DIRS[(d+2)%6];i,_,_=_target(x+dx1,y+dy1,L);k,_,_=_target(x+dx2,y+dy2,L)
            if i==j or k==j or i==k:continue
            a,b=(i,k) if i<k else (k,i);key=(a,j,b);acc[key]=acc.get(key,0)+(1 if d%2==0 else -1)
    rows=[(i,j,k,g) for (i,j,k),g in sorted(acc.items()) if g]
    arr=np.asarray(rows,np.int64);trip=np.ascontiguousarray(arr[:,:3]);gamma=np.ascontiguousarray(arr[:,3].astype(np.int8))
    n=len(coords);counts=np.zeros(n,np.int64)
    for t in range(len(trip)):
        for a in range(3):counts[trip[t,a]]+=1
    mx=int(counts.max()) if len(counts) else 0;inc=-np.ones((n,mx),np.int64);pos=np.zeros(n,np.int64)
    for t in range(len(trip)):
        for a in range(3):s=trip[t,a];inc[s,pos[s]]=t;pos[s]+=1
    return trip,gamma,np.ascontiguousarray(inc),np.ascontiguousarray(counts)

def build_state(L,params):
    m,d1,d2,g,beta=map(float,params);F=build_F(int(L),m,d1,d2);V=np.ascontiguousarray(g*jastrow_basis(int(L)))
    _,b,q3=geometry(int(L));J=np.ones(len(b),float);ang=2*np.pi*q3/3.;oc=np.cos(ang);os=np.sin(ang)
    return F,V,b,J,np.ascontiguousarray(oc),np.ascontiguousarray(os),beta

def he_X_config(L,spins):
    trip,gamma,_,_=he_phase_data(int(L)); x=0.0
    for t in range(len(trip)):
        i,j,k=trip[t]; x += 0.125*gamma[t]*spins[i]*spins[j]*spins[k]
    return x

def n_sites(L): return 3*int(L)*int(L)
