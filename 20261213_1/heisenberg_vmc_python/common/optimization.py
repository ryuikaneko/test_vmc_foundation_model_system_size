"""Shared optimization helpers for direct-size and foundation-size runs.

Crucially, Pfaffian finite differences use log-magnitude + unit phase.  Absolute
Pfaffians are never formed. Jastrow and Huse-Elser derivatives are analytic.
"""
from __future__ import annotations
import numpy as np
from . import pfaffian as pf
from .runner import load_model, phase_data
from . import vmc

def log_derivatives(model_name,L,x,cfg,hrel=2e-4):
    mod=load_model(model_name);x=np.asarray(x,float);cfg=np.ascontiguousarray(cfg,np.int8)
    F0,*_=mod.build_state(int(L),x); l0,p0=pf.batch_logphase(F0,cfg)
    O=np.zeros((len(cfg),len(x)),np.complex128)
    for k in mod.F_PARAM_INDICES:
        h=hrel*max(1.0,abs(x[k]));xp=x.copy();xm=x.copy();xp[k]+=h;xm[k]-=h
        Fp,*_=mod.build_state(int(L),xp);Fm,*_=mod.build_state(int(L),xm)
        lp,pp=pf.batch_logphase(Fp,cfg);lm,pm=pf.batch_logphase(Fm,cfg)
        for a in range(len(cfg)):
            rp=pf.relative_amplitude(lp[a],pp[a],l0[a],p0[a]);rm=pf.relative_amplitude(lm[a],pm[a],l0[a],p0[a])
            O[a,k]=(rp-rm)/(2*h)
    jk=mod.JASTROW_PARAM_INDEX
    B=mod.jastrow_basis(int(L))
    for a,s in enumerate(cfg): O[a,jk]=0.5*float(s.astype(float)@(B@s.astype(float)))
    pk=mod.PHASE_PARAM_INDEX
    if pk is not None:
        for a,s in enumerate(cfg): O[a,pk]=1j*mod.he_X_config(int(L),s)
    return O

def sr_direction(E,O,diag=0.02):
    E=np.asarray(E,np.complex128);O=np.asarray(O,np.complex128);Oc=O-O.mean(0);Ec=E-E.mean()
    S=np.real(Oc.conj().T@Oc)/len(E);g=2*np.real(Oc.conj().T@Ec)/len(E)
    reg=S+diag*np.diag(np.diag(S)+1e-8)+1e-8*np.eye(S.shape[0])
    try:d=-np.linalg.solve(reg,g)
    except np.linalg.LinAlgError:d=-np.linalg.pinv(reg,rcond=1e-10)@g
    return d,S,g

def sample_for_sr(model_name,L,x,seed=1,ntherm=1500,nsamp=800,skip=6,refresh=24,global_prob=.2):
    mod=load_model(model_name);F,V,b,J,oc,os,beta=mod.build_state(int(L),x);n=F.shape[0]//2;trip,gamma,inc,counts=phase_data(mod,L,n)
    E,_,_,_,Cfg,acc,_,_=vmc.sample(F,V,b,J,oc,os,float(beta),trip,gamma,inc,counts,ntherm,nsamp,skip,refresh,seed,min(256,n*(n-1)//2),global_prob)
    return E,Cfg,acc

def _sr_regularized_condition(S,diag):
    reg=S+diag*np.diag(np.diag(S)+1e-8)+1e-8*np.eye(S.shape[0])
    ev=np.linalg.eigvalsh(0.5*(reg+reg.T))
    return float(np.max(ev)/max(float(np.min(ev)),1e-30))


def one_sr_step(model_name,L,x,seed=1,diag=.02,eta=.05,hrel=2e-4,
                hrel_candidates=None,adaptive_condition_max=1e6,
                adaptive_gradient_max=1.0,trust_radius=None,**sample_kw):
    """One-size SR step with optional adaptive finite differences and trust radius."""
    x=np.asarray(x,float)
    E,Cfg,acc=sample_for_sr(model_name,L,x,seed=seed,**sample_kw)
    candidates=[float(hrel)] if hrel_candidates is None else [float(z) for z in hrel_candidates]
    adaptive=hrel_candidates is not None
    attempts=[]; accepted=None
    for h in candidates:
        O=log_derivatives(model_name,L,x,Cfg,hrel=h)
        d,S,g=sr_direction(E,O,diag)
        cond=_sr_regularized_condition(S,diag)
        gn=float(np.linalg.norm(g))
        finite=bool(np.isfinite(cond) and np.isfinite(gn) and np.all(np.isfinite(d)))
        good=(finite and cond<=float(adaptive_condition_max) and gn<=float(adaptive_gradient_max)) if adaptive else finite
        attempts.append({'hrel':h,'sr_metric_condition':cond,'total_gradient_norm':gn,'acceptable':bool(good)})
        if good:
            accepted=(h,O,d,S,g,cond); break
    skipped=False
    if accepted is None:
        # Safe failure: do not update using an untrusted numerical derivative.
        h=candidates[-1]
        O=log_derivatives(model_name,L,x,Cfg,hrel=h)
        d,S,g=sr_direction(E,O,diag)
        cond=_sr_regularized_condition(S,diag)
        d=np.zeros_like(d); skipped=True
    else:
        h,O,d,S,g,cond=accepted
    proposed=float(eta)*d
    unscaled=float(np.linalg.norm(proposed))
    scale=1.0
    if trust_radius is not None:
        if trust_radius<=0: raise ValueError('trust_radius must be positive when supplied')
        if unscaled>float(trust_radius) and unscaled>1e-30:
            scale=float(trust_radius)/unscaled
    step=scale*proposed
    return x+step,dict(
        E=E,O=O,acc=acc,direction=d,S=S,grad=g,
        selected_hrel=float(h),adaptive_fd=bool(adaptive),adaptive_fd_attempts=attempts,
        adaptive_fd_update_skipped=bool(skipped),sr_metric_condition=float(cond),
        trust_radius=None if trust_radius is None else float(trust_radius),trust_scale=float(scale),
        unscaled_step_norm=unscaled,applied_step_norm=float(np.linalg.norm(step)),
    )

def foundation_objective(model_name,size_law,sizes,seeds=(11,23),**sampler_kw):
    rows=[];mod=load_model(model_name)
    for L in sizes:
        N=mod.n_sites(int(L)); x=size_law.values(L,N)
        for seed in seeds:
            E,_,acc=sample_for_sr(model_name,L,x,seed=seed,**sampler_kw)
            rows.append((L,N,float(E.real.mean()/N),float(acc),x.copy()))
    return rows
