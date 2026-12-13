"""Shared execution layer for single-size and size-law/foundation runs.

Model-specific code only builds physics objects.  All sampling, statistics and
parameter-provider plumbing live here, so a single-size run and a future
foundation-size-law run exercise the same code path.
"""
from __future__ import annotations
import importlib
import numpy as np
from . import vmc
from .metrics import summarize_chains

MODELS={'chain':'chain.model','square':'square.model','triangular':'triangular.model'}

def load_model(name):
    if name not in MODELS: raise ValueError(f'unknown model {name}')
    return importlib.import_module(MODELS[name])

def phase_data(mod,L,n):
    return mod.he_phase_data(int(L)) if hasattr(mod,'he_phase_data') else vmc.empty_phase_data(n)

def evaluate_one(name,L,params,seed=1,ntherm=1500,nsamp=1000,skip=6,refresh=24,npairs=1024,global_prob=0.2):
    mod=load_model(name); params=np.asarray(params,float)
    F,V,b,J,oc,os,beta=mod.build_state(int(L),params);n=F.shape[0]//2
    trip,gamma,inc,counts=phase_data(mod,L,n)
    E,Mz2,SQ,S2,Cfg,acc,logpf,phasepf=vmc.sample(
        F,V,b,J,oc,os,float(beta),trip,gamma,inc,counts,
        ntherm,nsamp,skip,refresh,int(seed),int(npairs),float(global_prob))
    out=vmc.summarize(E,Mz2,SQ,S2,n)
    out['Mz2']*=float(getattr(mod,'MZ2_SCALE',1.0))
    out.update(dict(L=int(L),N=n,acceptance=float(acc),logabs_pf=float(logpf),
                    pf_phase_real=float(phasepf.real),pf_phase_imag=float(phasepf.imag)))
    return out,dict(E=E,Mz2=Mz2,SQ=SQ,S2=S2,Cfg=Cfg)

def evaluate_chains(name,L,params,seeds=(11,23,37,51),**kw):
    mod=load_model(name); rows=[]
    for seed in seeds:
        r,_=evaluate_one(name,L,params,seed=seed,**kw)
        rows.append({k:r[k] for k in ('E_per_site','vscore','Mz2','SQ','S2','acceptance')})
    out=summarize_chains(rows);out.update(L=int(L),N=mod.n_sites(int(L)))
    return out

def evaluate_provider(name,L,provider,seeds=(11,23,37,51),**kw):
    """Evaluate any parameter provider using the canonical sampler path."""
    mod=load_model(name); N=mod.n_sites(int(L)); x=np.asarray(provider.values(int(L),N),float)
    if len(x)!=len(mod.PARAM_NAMES):
        raise ValueError(f'{name}: expected {len(mod.PARAM_NAMES)} params {mod.PARAM_NAMES}, got {len(x)}')
    out=evaluate_chains(name,int(L),x,seeds=seeds,**kw)
    out['params']=dict(zip(mod.PARAM_NAMES,map(float,x)))
    return out

def evaluate_sizes(name,sizes,provider,seeds=(11,23,37,51),**kw):
    return [evaluate_provider(name,int(L),provider,seeds=seeds,**kw) for L in sizes]
