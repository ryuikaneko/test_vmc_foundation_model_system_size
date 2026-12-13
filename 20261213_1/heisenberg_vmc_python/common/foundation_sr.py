"""Shared stochastic-reconfiguration machinery for size-conditioned models.

This module is model agnostic.  Chain, square and triangular models enter only
through the common model interface loaded by :mod:`common.runner`.

In raw coordinates the shared coefficient vector C[p,k] parameterizes

    x_p(L,N) = sum_k C[p,k] b_k(L,N).

SR may use an invertible support-preserving transformed feature matrix
B[p,k](L,N); public/checkpoint coefficients are converted back to the raw
named basis.

and one SR step combines all training sizes in the *coefficient* space.  Each
size is sampled/centered separately, then its SR metric and force are averaged
across sizes.  Diagnostics decompose the final shared update into additive
per-size contributions.
"""
from __future__ import annotations

import json
import numpy as np

from .optimization import log_derivatives, sample_for_sr
from .runner import load_model
from .size_law import parameter_basis_matrix


def build_train_mask(param_names, bases, mask_json=None, train_bases_json=None):
    """Return a boolean ``[n_param, n_basis]`` trainability mask.

    Omitting both mask arguments preserves the legacy behavior: every
    coefficient is trainable. ``mask_json`` accepts an explicit 0/1 matrix.
    ``train_bases_json`` accepts a mapping such as::

        {"m_xy": ["logL_over_L"], "delta3": ["1"], "gJ": ["invL"]}

    Parameters omitted from the mapping are frozen.
    """
    if mask_json is not None and train_bases_json is not None:
        raise ValueError('use only one of --train-mask-json or --train-bases-json')

    param_names=list(param_names); bases=list(bases)
    shape=(len(param_names),len(bases))
    if mask_json is None and train_bases_json is None:
        return np.ones(shape,dtype=bool)

    if mask_json is not None:
        raw=np.asarray(json.loads(mask_json) if isinstance(mask_json,str) else mask_json)
        if raw.shape != shape:
            raise ValueError(f'train mask shape must be {shape}, got {raw.shape}')
        if not np.all(np.isin(raw,[0,1,False,True])):
            raise ValueError('train mask entries must be only 0/1 or false/true')
        mask=raw.astype(bool)
    else:
        spec=json.loads(train_bases_json) if isinstance(train_bases_json,str) else train_bases_json
        if not isinstance(spec,dict):
            raise ValueError('--train-bases-json must decode to a JSON object')
        unknown_params=sorted(set(spec)-set(param_names))
        if unknown_params:
            raise ValueError(
                f'unknown parameter name(s) in train-bases JSON: {unknown_params}; '
                f'available={tuple(param_names)}'
            )
        mask=np.zeros(shape,dtype=bool)
        basis_index={b:k for k,b in enumerate(bases)}
        for p,selected in spec.items():
            if not isinstance(selected,list):
                raise ValueError(f'train bases for {p} must be a JSON list')
            unknown_bases=sorted(set(selected)-set(bases))
            if unknown_bases:
                raise ValueError(
                    f'unknown/unlisted basis name(s) for {p}: {unknown_bases}; '
                    f'--bases={tuple(bases)}'
                )
            pi=param_names.index(p)
            for b in selected:
                mask[pi,basis_index[b]]=True

    if not np.any(mask):
        raise ValueError('train mask freezes every coefficient; at least one coefficient must be trainable')
    return mask


def coefficient_names(param_names, bases):
    """Canonical flattened coefficient names in row-major C[p,k] order."""
    return [f'{p}__{b}' for p in param_names for b in bases]


def safe_cosine(a, b, eps=1e-30):
    """Cosine similarity, returning NaN when either vector is numerically zero."""
    a=np.asarray(a,float); b=np.asarray(b,float)
    na=float(np.linalg.norm(a)); nb=float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return float('nan')
    return float(np.dot(a,b)/(na*nb))


def _assemble_shared_sr(model_name, sizes, C, bases, active, sampled, hrel, basis_transform=None):
    """Build the equal-size shared SR system from fixed MC samples.

    ``sampled`` contains one fixed ``(L, N, Bp, x, E, Cfg, acc)`` tuple per
    training size.  Reusing those configurations across finite-difference
    candidates isolates derivative-step sensitivity from Monte Carlo noise.
    """
    npar,nb=C.shape
    S_acc=np.zeros((len(active),len(active)),float)
    g_acc=np.zeros(len(active),float)
    train=[]
    per_size=[]
    for L,N,Bp,x,E,Cfg,acc in sampled:
        O=log_derivatives(model_name,L,x,Cfg,hrel=hrel)
        OC_full=(O[:,:,None]*Bp[None,:,:]).reshape(len(O),npar*nb)
        OC=OC_full[:,active]
        Oc=OC-OC.mean(0)
        e=E/float(N)
        ec=e-e.mean()
        S_L=np.real(Oc.conj().T@Oc)/len(e)
        g_L=2*np.real(Oc.conj().T@ec)/len(e)
        S_acc += S_L
        g_acc += g_L
        train.append((L,float(np.real(e).mean()),float(acc),x.copy()))
        per_size.append({'L':L,'S_active':S_L,'g_active':g_L})
    nsize=len(sampled)
    return S_acc/float(nsize), g_acc/float(nsize), train, per_size


def _regularized_sr(S, g, diag):
    reg=S+diag*np.diag(np.diag(S)+1e-8)+1e-8*np.eye(len(g))
    evals=np.linalg.eigvalsh(0.5*(reg+reg.T))
    mine=float(np.min(evals)); maxe=float(np.max(evals))
    cond=float(maxe/max(mine,1e-30))
    return reg,evals,cond


def _trust_scale_for_physical_step(C, d_matrix, eta, bases, sizes, n_sites_fn,
                                   basis_transform, trust_radius):
    """Scale a coefficient update by a trust radius in physical parameters.

    The radius bounds ``max_L ||Delta theta(L)||_2`` rather than a coordinate-
    dependent coefficient norm.  This remains meaningful for transformed or
    sparse size-law bases.
    """
    max_norm=0.0
    npar=C.shape[0]
    for L in sizes:
        N=n_sites_fn(int(L))
        Bp=parameter_basis_matrix(bases,int(L),N,npar,basis_transform)
        dx=np.sum((float(eta)*d_matrix)*Bp,axis=1)
        max_norm=max(max_norm,float(np.linalg.norm(dx)))
    if trust_radius is None:
        return 1.0,max_norm
    trust_radius=float(trust_radius)
    if trust_radius <= 0:
        raise ValueError('trust_radius must be positive when supplied')
    if max_norm <= trust_radius or max_norm <= 1e-30:
        return 1.0,max_norm
    return trust_radius/max_norm,max_norm


def foundation_sr_step(model_name, sizes, C, bases, train_mask, seed0, diag, eta,
                       sampler_kw, hrel, basis_transform=None, *,
                       hrel_candidates=None, adaptive_condition_max=1e6,
                       adaptive_gradient_max=1.0, trust_radius=None):
    """Perform one shared SR step across multiple system sizes.

    Each size is sampled and centered separately.  The shared system is

        S = mean_L S_L,   g = mean_L g_L,

    followed by one regularized SR solve in coefficient space.

    If ``hrel_candidates`` is supplied, the Monte Carlo configurations are
    sampled only once and reused for every finite-difference candidate.  The
    candidates are tried in the provided order; the first one whose regularized
    SR condition number and total gradient norm satisfy the requested limits is
    accepted.  If none passes, the update is safely skipped.

    ``trust_radius`` bounds the maximum physical parameter displacement
    ``||Delta theta(L)||_2`` over training sizes after multiplying by ``eta``.
    """
    mod=load_model(model_name)
    C=np.asarray(C,float)
    npar,nb=C.shape
    mask=np.asarray(train_mask,dtype=bool)
    if mask.shape != C.shape:
        raise ValueError(f'train mask shape must match coefficient matrix {C.shape}, got {mask.shape}')
    active=np.flatnonzero(mask.ravel())
    if len(active)==0:
        raise ValueError('train mask freezes every coefficient')
    sizes=[int(L) for L in sizes]
    if len(sizes)==0:
        raise ValueError('sizes must contain at least one system size')

    # Sample once.  This is essential for adaptive FD: candidate h values are
    # compared on identical configurations rather than different MC noise.
    sampled=[]
    for q,L in enumerate(sizes):
        N=mod.n_sites(L)
        Bp=parameter_basis_matrix(bases,L,N,npar,basis_transform)
        x=np.sum(C*Bp,axis=1)
        E,Cfg,acc=sample_for_sr(model_name,L,x,seed=seed0+7919*q,**sampler_kw)
        sampled.append((L,N,Bp,x,E,Cfg,acc))

    if hrel_candidates is None:
        candidates=[float(hrel)]
        adaptive=False
    else:
        candidates=[float(z) for z in hrel_candidates]
        if not candidates:
            raise ValueError('hrel_candidates must contain at least one value')
        if any((not np.isfinite(z)) or z<=0 for z in candidates):
            raise ValueError('all hrel_candidates must be positive finite numbers')
        adaptive=True

    attempts=[]; chosen=None
    for h in candidates:
        S,g,train,per_size=_assemble_shared_sr(
            model_name,sizes,C,bases,active,sampled,h,basis_transform
        )
        reg,evals,cond=_regularized_sr(S,g,diag)
        grad_norm=float(np.linalg.norm(g))
        finite=bool(np.isfinite(cond) and np.isfinite(grad_norm))
        acceptable=(
            finite and cond <= float(adaptive_condition_max)
            and grad_norm <= float(adaptive_gradient_max)
        ) if adaptive else finite
        attempts.append({
            'hrel':float(h),'sr_metric_condition':cond,
            'total_gradient_norm':grad_norm,'acceptable':bool(acceptable),
        })
        if acceptable:
            chosen=(float(h),S,g,train,per_size,reg,evals,cond)
            break

    if chosen is None:
        # Preserve the MC training diagnostics from the numerically least bad
        # attempt, but do not move the variational state on an untrusted
        # derivative estimate.
        finite_attempts=[(i,a) for i,a in enumerate(attempts)
                         if np.isfinite(a['sr_metric_condition']) and np.isfinite(a['total_gradient_norm'])]
        if finite_attempts:
            idx=min(finite_attempts,key=lambda ia:(ia[1]['sr_metric_condition'],ia[1]['total_gradient_norm']))[0]
        else:
            idx=len(attempts)-1
        h=candidates[idx]
        S,g,train,per_size=_assemble_shared_sr(
            model_name,sizes,C,bases,active,sampled,h,basis_transform
        )
        reg,evals,cond=_regularized_sr(S,g,diag)
        update_skipped=True
        selected_hrel=float(h)
    else:
        selected_hrel,S,g,train,per_size,reg,evals,cond=chosen
        update_skipped=False

    G=np.stack([z['g_active'] for z in per_size],axis=1)/float(len(sizes))
    try:
        D_contrib=-np.linalg.solve(reg,G)
    except np.linalg.LinAlgError:
        D_contrib=-np.linalg.pinv(reg,rcond=1e-10)@G
    d_active=np.sum(D_contrib,axis=1)
    if update_skipped:
        d_active=np.zeros_like(d_active)
        D_contrib=np.zeros_like(D_contrib)
    d=np.zeros(npar*nb,float)
    d[active]=d_active
    d_matrix=d.reshape(C.shape)

    trust_scale,unscaled_max_physical_step=_trust_scale_for_physical_step(
        C,d_matrix,eta,bases,sizes,mod.n_sites,basis_transform,trust_radius
    )
    applied_step=float(eta)*float(trust_scale)*d_matrix
    C_new=C+applied_step

    total_norm=float(np.linalg.norm(d_active))
    total_sq=float(np.dot(d_active,d_active))
    for j,z in enumerate(per_size):
        g_full=np.zeros(npar*nb,float); g_full[active]=z['g_active']
        dc_active=D_contrib[:,j]
        dc_full=np.zeros(npar*nb,float); dc_full[active]=dc_active
        z['g_full']=g_full
        z['sr_contrib_full']=dc_full
        z['grad_norm']=float(np.linalg.norm(z['g_active']))
        z['metric_trace']=float(np.trace(z['S_active']))
        z['metric_fro_norm']=float(np.linalg.norm(z['S_active']))
        z['sr_contrib_norm']=float(np.linalg.norm(dc_active))
        z['sr_contrib_cos_total']=safe_cosine(dc_active,d_active)
        z['sr_contrib_projection_fraction']=(
            float(np.dot(dc_active,d_active))/total_sq if total_sq>1e-30 else float('nan')
        )

    cosines=[]
    for i in range(len(per_size)):
        for j in range(i+1,len(per_size)):
            cosines.append({
                'L1':per_size[i]['L'],'L2':per_size[j]['L'],
                'cosine':safe_cosine(per_size[i]['g_active'],per_size[j]['g_active']),
            })
    cos_values=[x['cosine'] for x in cosines]
    finite_cos=np.asarray([x for x in cos_values if np.isfinite(x)],float)

    # Recompute the actual maximum physical displacement after trust scaling.
    actual_max_physical_step=0.0
    for L in sizes:
        N=mod.n_sites(L)
        Bp=parameter_basis_matrix(bases,L,N,npar,basis_transform)
        dx=np.sum(applied_step*Bp,axis=1)
        actual_max_physical_step=max(actual_max_physical_step,float(np.linalg.norm(dx)))

    diag_data={
        'per_size':per_size,'gradient_cosines':cosines,
        'mean_gradient_cosine':float(np.mean(finite_cos)) if len(finite_cos) else float('nan'),
        'min_gradient_cosine':float(np.min(finite_cos)) if len(finite_cos) else float('nan'),
        'max_gradient_cosine':float(np.max(finite_cos)) if len(finite_cos) else float('nan'),
        'total_gradient_norm':float(np.linalg.norm(g)),
        'total_update_norm':total_norm,
        'applied_update_norm':float(np.linalg.norm(applied_step.ravel()[active])),
        'sr_metric_min_eig':float(np.min(evals)),
        'sr_metric_max_eig':float(np.max(evals)),
        'sr_metric_condition':float(cond),
        'active_indices':active.copy(),
        'selected_hrel':float(selected_hrel),
        'adaptive_fd':bool(adaptive),
        'adaptive_fd_attempts':attempts,
        'adaptive_fd_update_skipped':bool(update_skipped),
        'trust_radius':None if trust_radius is None else float(trust_radius),
        'trust_scale':float(trust_scale),
        'unscaled_max_physical_step':float(unscaled_max_physical_step),
        'max_physical_step':float(actual_max_physical_step),
    }
    return C_new,train,diag_data


# Backward-compatible alias used by earlier analysis scripts.
sr_coeff_step=foundation_sr_step
