"""One projection-free/RBM-free sampler shared by chain, square and triangular.

Optional Huse-Elser phase is represented by a generic weighted three-spin
hypergraph.  Passing empty triplet arrays and beta=0 gives the plain sampler.
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit
from . import pfaffian as pf
from . import jastrow as jas

@njit(cache=True)
def random_sz0(n):
    s=-np.ones(n,np.int8); idx=np.arange(n)
    for i in range(n-1,0,-1):
        j=np.random.randint(i+1); tmp=idx[i]; idx[i]=idx[j]; idx[j]=tmp
    for k in range(n//2): s[idx[k]]=1
    return s

@njit(cache=True)
def phase_delta_two_flip(sp,p,q,trip,gamma,inc,counts):
    if trip.shape[0] == 0:
        return 0.0
    dx=0.0
    for aa in range(counts[p]):
        t=inc[p,aa]; a=trip[t,0]; b=trip[t,1]; c=trip[t,2]
        if a==q or b==q or c==q: continue
        dx += -0.25*gamma[t]*sp[a]*sp[b]*sp[c]
    for aa in range(counts[q]):
        t=inc[q,aa]; a=trip[t,0]; b=trip[t,1]; c=trip[t,2]
        if a==p or b==p or c==p: continue
        dx += -0.25*gamma[t]*sp[a]*sp[b]*sp[c]
    return dx

@njit(cache=True)
def extra_phase_ratio(sp,p,q,beta,trip,gamma,inc,counts):
    if beta == 0.0 or trip.shape[0] == 0:
        return 1.0 + 0.0j
    dx=phase_delta_two_flip(sp,p,q,trip,gamma,inc,counts)
    return np.exp(1j*beta*dx)

@njit(cache=True)
def local_energy(F,Ainv,G,orb,sp,V,h,bonds,J,beta,trip,gamma,inc,counts):
    e=0.0+0.0j
    for bb in range(bonds.shape[0]):
        i=bonds[bb,0]; j=bonds[bb,1]; jj=J[bb]
        e += 0.25*jj*sp[i]*sp[j]
        if sp[i] != sp[j]:
            r=pf.pf_ratio_two_spin_flip(F,Ainv,G,orb,sp,i,j)
            dj=jas.delta_two_flip(V,h,sp,i,j)
            pr=extra_phase_ratio(sp,i,j,beta,trip,gamma,inc,counts)
            e += 0.5*jj*r*np.exp(dj)*pr
    return e

@njit(cache=True)
def pair_flip_ratio(F,Ainv,G,orb,sp,V,h,i,j,beta,trip,gamma,inc,counts):
    if sp[i] == sp[j]: return 0.0+0.0j
    r=pf.pf_ratio_two_spin_flip(F,Ainv,G,orb,sp,i,j)
    dj=jas.delta_two_flip(V,h,sp,i,j)
    return r*np.exp(dj)*extra_phase_ratio(sp,i,j,beta,trip,gamma,inc,counts)

@njit(cache=True)
def observables(F,Ainv,G,orb,sp,V,h,order_cos,order_sin,beta,trip,gamma,inc,counts,npairs):
    n=sp.size; Ptot=n*(n-1)//2; K=min(npairs,Ptot)
    re=0.0; im=0.0
    for i in range(n):
        re += sp[i]*order_cos[i]; im += sp[i]*order_sin[i]
    mz2 = (re*re+im*im)/(n*n)
    acc_order=0.0+0.0j; acc_off=0.0+0.0j
    if K == Ptot:
        for i in range(n-1):
            for j in range(i+1,n):
                flip=pair_flip_ratio(F,Ainv,G,orb,sp,V,h,i,j,beta,trip,gamma,inc,counts)
                dot2=0.5*sp[i]*sp[j] + flip
                eta=order_cos[i]*order_cos[j]+order_sin[i]*order_sin[j]
                acc_order += eta*dot2
                acc_off += flip
        scale=1.0
    else:
        for _ in range(K):
            i=np.random.randint(n); j=np.random.randint(n-1)
            if j>=i: j+=1
            flip=pair_flip_ratio(F,Ainv,G,orb,sp,V,h,i,j,beta,trip,gamma,inc,counts)
            dot2=0.5*sp[i]*sp[j] + flip
            eta=order_cos[i]*order_cos[j]+order_sin[i]*order_sin[j]
            acc_order += eta*dot2; acc_off += flip
        scale=Ptot/max(K,1)
    # S(Q)=1/N sum_ij eta_ij <Si.Sj>; self term is 3/4 N.
    sq=(0.75*n + scale*acc_order)/n
    # In fixed Sz=0: S_tot^2=N/2 + sum_{i<j} flip-ratio.
    s2=n/2.0 + scale*acc_off
    return mz2, sq, s2

@njit(cache=True)
def _proposal(sp,bonds,global_prob):
    n=sp.size
    if global_prob>0 and np.random.random()<global_prob:
        p=np.random.randint(n)
        for _ in range(4*n):
            q=np.random.randint(n-1)
            if q>=p:q+=1
            if sp[p]!=sp[q]: return p,q
    bb=np.random.randint(bonds.shape[0]); return bonds[bb,0],bonds[bb,1]

@njit(cache=True)
def sample(F,V,bonds,J,order_cos,order_sin,beta,trip,gamma,inc,counts,
           ntherm,nsamp,skip,refresh_every,seed,npairs,global_prob=0.2):
    np.random.seed(seed); n=F.shape[0]//2
    # Avoid starting on a Pfaffian node.  Absolute amplitudes are never formed;
    # this test is entirely in log-magnitude/phase form.
    ok=False
    sp=random_sz0(n); orb=pf.init_orbitals(sp)
    for _ in range(64):
        A0=pf.build_selected_matrix(F,orb)
        la0,ph0=pf.pfaffian_logphase(A0)
        if np.isfinite(la0) and abs(ph0)>0.0:
            ok=True; break
        sp=random_sz0(n); orb=pf.init_orbitals(sp)
    if not ok:
        raise ValueError('could not find a nonzero-Pfaffian Sz=0 initial configuration')
    logpf,phasepf,Ainv,G=pf.refresh_log_state(F,orb); h=jas.field(V,sp)
    E=np.empty(nsamp,np.complex128); Mz2=np.empty(nsamp,float); SQ=np.empty(nsamp,np.complex128); S2=np.empty(nsamp,np.complex128); Cfg=np.empty((nsamp,n),np.int8)
    acc=0; prop=0; since=0; k=0
    for step in range(ntherm+nsamp*skip):
        p,q=_proposal(sp,bonds,global_prob); prop+=1
        if sp[p]!=sp[q]:
            r=pf.pf_ratio_two_spin_flip(F,Ainv,G,orb,sp,p,q)
            ar=abs(r)
            if ar>1e-300 and np.isfinite(ar):
                dj=jas.delta_two_flip(V,h,sp,p,q)
                # Extra HE phase has unit modulus and therefore does not affect |Psi|^2 sampling.
                lp=2.0*(math.log(ar)+dj)
                if math.log(max(np.random.random(),1e-300))<min(0.0,lp):
                    rr=pf.accept_two_spin_flip(F,Ainv,G,orb,sp,p,q)
                    logpf,phasepf=pf.update_log_state(logpf,phasepf,rr)
                    jas.accept_two_flip(V,h,sp,p,q)
                    sp[p]=-sp[p];sp[q]=-sp[q];acc+=1;since+=1
                    if since>=refresh_every:
                        orb=pf.init_orbitals(sp);logpf,phasepf,Ainv,G=pf.refresh_log_state(F,orb);since=0
        if step>=ntherm and ((step-ntherm+1)%skip==0):
            E[k]=local_energy(F,Ainv,G,orb,sp,V,h,bonds,J,beta,trip,gamma,inc,counts)
            Mz2[k],SQ[k],S2[k]=observables(F,Ainv,G,orb,sp,V,h,order_cos,order_sin,beta,trip,gamma,inc,counts,npairs)
            Cfg[k]=sp; k+=1
    return E,Mz2,SQ,S2,Cfg,acc/max(prop,1),logpf,phasepf

def empty_phase_data(n):
    return (np.empty((0,3),np.int64),np.empty(0,np.int8),
            np.empty((n,0),np.int64),np.zeros(n,np.int64))

def summarize(E,Mz2,SQ,S2,nsite):
    e=np.asarray(E); em=e.mean(); var=max(float(np.mean(np.abs(e)**2)-abs(em)**2),0.0)
    return dict(E_per_site=float(em.real/nsite), variance=var,
                vscore=float(nsite*var/(abs(em)**2)) if abs(em)>0 else float('nan'),
                Mz2=float(np.mean(Mz2)), SQ=float(np.real(np.mean(SQ))), S2=float(np.real(np.mean(S2))))
