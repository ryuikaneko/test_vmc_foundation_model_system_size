#!/usr/bin/env python3
"""Jointly optimize an affine size law across several lattice sizes.

The command-line interface is intentionally model agnostic.  All shared
foundation-SR logic lives in :mod:`common.foundation_sr`; this script is only
responsible for CLI parsing, validation, CSV/JSON logging, and checkpointing.

By default every coefficient C[p,k] is trainable, preserving historical
behavior. Optional parameter-wise masks can freeze selected coefficients.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from common.foundation_sr import (
    build_train_mask,
    coefficient_names,
    foundation_sr_step,
    sr_coeff_step,  # backward-compatible import surface
)
from common.runner import evaluate_sizes, load_model
from common.size_law import AffineSizeLaw, fit_parameter_basis_transform


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=['chain','square','triangular'])
    ap.add_argument('--sizes',required=True,help='comma-separated L values')
    ap.add_argument('--bases',required=True,help='e.g. 1,invL2,logL_over_L,invL')
    ap.add_argument('--coeff-json',required=True,help='initial RAW-basis [n_param,n_basis] coefficient matrix')
    ap.add_argument('--basis-transform',choices=['none','center-normalize','orthonormal'],default='none',
        help='SR coefficient preconditioning fitted on --sizes; physical size-law family is unchanged')
    mask_group=ap.add_mutually_exclusive_group()
    mask_group.add_argument('--train-mask-json',default=None,
        help='optional 0/1 [n_param,n_basis] matrix; 1=train, 0=freeze. Omit for legacy all-coefficients training')
    mask_group.add_argument('--train-bases-json',default=None,
        help='optional JSON object mapping parameter names to trainable basis names; omitted parameters are frozen')
    ap.add_argument('--niter',type=int,default=100)
    ap.add_argument('--eta',type=float,default=0.02)
    ap.add_argument('--diag',type=float,default=0.05)
    ap.add_argument('--hrel',type=float,default=2e-4,help='legacy fixed relative finite-difference step')
    ap.add_argument('--adaptive-hrel-list',default=None,
        help='optional comma-separated finite-difference candidates tried in order on identical MC samples')
    ap.add_argument('--adaptive-condition-max',type=float,default=1e6,
        help='maximum regularized SR condition number accepted by adaptive finite differences')
    ap.add_argument('--adaptive-gradient-max',type=float,default=1.0,
        help='maximum shared gradient norm accepted by adaptive finite differences')
    ap.add_argument('--trust-radius',type=float,default=None,
        help='optional max L2 physical-parameter displacement per training size and SR iteration')
    ap.add_argument('--nsamp',type=int,default=500)
    ap.add_argument('--ntherm',type=int,default=1200)
    ap.add_argument('--skip',type=int,default=6)
    ap.add_argument('--refresh',type=int,default=24)
    ap.add_argument('--global-prob',type=float,default=0.2)
    ap.add_argument('--seed',type=int,default=301)
    ap.add_argument('--validate-every',type=int,default=10)
    ap.add_argument('--val-nsamp',type=int,default=1000)
    ap.add_argument('--val-ntherm',type=int,default=1500)
    ap.add_argument('--val-npairs',type=int,default=1024,help='pair samples for checkpoint observables; energy model selection can use a small value')
    ap.add_argument('--val-seeds',default='11,23')
    ap.add_argument('--out',default='opt_foundation')
    a=ap.parse_args()

    mod=load_model(a.model)
    hrel_candidates=None
    if a.adaptive_hrel_list is not None:
        try:
            hrel_candidates=[float(z) for z in a.adaptive_hrel_list.split(',') if z.strip()]
        except ValueError as exc:
            raise SystemExit(f'invalid --adaptive-hrel-list: {exc}')
        if not hrel_candidates or any((not np.isfinite(z)) or z<=0 for z in hrel_candidates):
            raise SystemExit('--adaptive-hrel-list must contain positive finite values')
    sizes=[int(z) for z in a.sizes.split(',')]
    bases=tuple(a.bases.split(','))
    try:
        C_raw0=np.asarray(json.loads(a.coeff_json),float)
    except json.JSONDecodeError as exc:
        raise SystemExit(f'invalid --coeff-json: {exc}')
    if C_raw0.shape != (len(mod.PARAM_NAMES),len(bases)):
        raise SystemExit(f'coeff shape must be {(len(mod.PARAM_NAMES),len(bases))}, got {C_raw0.shape}')
    try:
        train_mask=build_train_mask(list(mod.PARAM_NAMES),list(bases),a.train_mask_json,a.train_bases_json)
    except (ValueError,json.JSONDecodeError) as exc:
        raise SystemExit(f'invalid train mask: {exc}')
    try:
        basis_transform=fit_parameter_basis_transform(
            bases,sizes,mod.PARAM_NAMES,train_mask,mod.n_sites,a.basis_transform
        )
    except ValueError as exc:
        raise SystemExit(f'invalid basis transform: {exc}')
    C=basis_transform.coeff_from_raw(C_raw0)

    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    hist=out/'history.csv'; val=out/'validation.csv'
    diag_csv=out/'sr_diagnostics.csv'; cos_csv=out/'gradient_cosines.csv'
    coeff_names=basis_transform.coefficient_labels(mod.PARAM_NAMES)
    raw_coeff_names=coefficient_names(mod.PARAM_NAMES,bases)
    active_names=[name for name,active in zip(coeff_names,train_mask.ravel()) if active]
    raw_log_fields=[f'raw__{name}' for name in raw_coeff_names] if a.basis_transform!='none' else []
    pair_names=[f'grad_cos_L{x}_L{y}' for i,x in enumerate(sizes) for y in sizes[i+1:]]
    per_size_summary=[]
    for L in sizes:
        per_size_summary += [
            f'grad_norm_L{L}',f'sr_contrib_norm_L{L}',
            f'sr_contrib_fraction_L{L}',f'sr_contrib_cos_total_L{L}'
        ]
    hist_fields=[
        'iter','mean_train_E_per_site','total_gradient_norm','total_update_norm','applied_update_norm',
        'sr_metric_min_eig','sr_metric_max_eig','sr_metric_condition','selected_hrel',
        'adaptive_fd_update_skipped','trust_scale','max_physical_step','unscaled_max_physical_step',
        'mean_gradient_cosine','min_gradient_cosine','max_gradient_cosine'
    ]+per_size_summary+pair_names+coeff_names+raw_log_fields
    diag_fields=[
        'iter','L','train_E_per_site','acceptance','grad_norm','metric_trace',
        'metric_fro_norm','sr_contrib_norm','sr_contrib_projection_fraction',
        'sr_contrib_cos_total'
    ]+[f'grad__{k}' for k in coeff_names]+[f'srcontrib__{k}' for k in coeff_names]

    print(json.dumps({
        'trainable_coefficients':active_names,
        'n_trainable':len(active_names),
        'n_total_coefficients':len(coeff_names),
        'basis_transform':basis_transform.metadata(),
        'adaptive_hrel_list':hrel_candidates,
        'adaptive_condition_max':a.adaptive_condition_max,
        'adaptive_gradient_max':a.adaptive_gradient_max,
        'trust_radius':a.trust_radius,
    }))

    with hist.open('w',newline='') as fh, val.open('w',newline='') as fv, \
         diag_csv.open('w',newline='') as fd, cos_csv.open('w',newline='') as fc:
        wh=csv.DictWriter(fh,fieldnames=hist_fields); wh.writeheader()
        wv=csv.DictWriter(fv,fieldnames=['iter','mean_E_per_site']+coeff_names+raw_log_fields); wv.writeheader()
        wd=csv.DictWriter(fd,fieldnames=diag_fields); wd.writeheader()
        wc=csv.DictWriter(fc,fieldnames=['iter','L1','L2','cosine']); wc.writeheader()
        best_C=C.copy(); best_E=np.inf; best_iter=0; best_diag=None

        for it in range(1,a.niter+1):
            C,train,diag_data=foundation_sr_step(
                a.model,sizes,C,bases,train_mask,a.seed+10007*it,a.diag,a.eta,
                dict(nsamp=a.nsamp,ntherm=a.ntherm,skip=a.skip,refresh=a.refresh,global_prob=a.global_prob),
                a.hrel,basis_transform,
                hrel_candidates=hrel_candidates,
                adaptive_condition_max=a.adaptive_condition_max,
                adaptive_gradient_max=a.adaptive_gradient_max,
                trust_radius=a.trust_radius,
            )
            rr={
                'iter':it,
                'mean_train_E_per_site':float(np.mean([t[1] for t in train])),
                'total_gradient_norm':diag_data['total_gradient_norm'],
                'total_update_norm':diag_data['total_update_norm'],
                'applied_update_norm':diag_data['applied_update_norm'],
                'sr_metric_min_eig':diag_data['sr_metric_min_eig'],
                'sr_metric_max_eig':diag_data['sr_metric_max_eig'],
                'sr_metric_condition':diag_data['sr_metric_condition'],
                'selected_hrel':diag_data['selected_hrel'],
                'adaptive_fd_update_skipped':int(diag_data['adaptive_fd_update_skipped']),
                'trust_scale':diag_data['trust_scale'],
                'max_physical_step':diag_data['max_physical_step'],
                'unscaled_max_physical_step':diag_data['unscaled_max_physical_step'],
                'mean_gradient_cosine':diag_data['mean_gradient_cosine'],
                'min_gradient_cosine':diag_data['min_gradient_cosine'],
                'max_gradient_cosine':diag_data['max_gradient_cosine'],
            }
            for z,t in zip(diag_data['per_size'],train):
                L=z['L']
                rr[f'grad_norm_L{L}']=z['grad_norm']
                rr[f'sr_contrib_norm_L{L}']=z['sr_contrib_norm']
                rr[f'sr_contrib_fraction_L{L}']=z['sr_contrib_projection_fraction']
                rr[f'sr_contrib_cos_total_L{L}']=z['sr_contrib_cos_total']
                dr={
                    'iter':it,'L':L,'train_E_per_site':t[1],'acceptance':t[2],
                    'grad_norm':z['grad_norm'],'metric_trace':z['metric_trace'],
                    'metric_fro_norm':z['metric_fro_norm'],'sr_contrib_norm':z['sr_contrib_norm'],
                    'sr_contrib_projection_fraction':z['sr_contrib_projection_fraction'],
                    'sr_contrib_cos_total':z['sr_contrib_cos_total'],
                }
                dr.update({f'grad__{k}':float(v) for k,v in zip(coeff_names,z['g_full'])})
                dr.update({f'srcontrib__{k}':float(v) for k,v in zip(coeff_names,z['sr_contrib_full'])})
                wd.writerow(dr)
            for c in diag_data['gradient_cosines']:
                rr[f"grad_cos_L{c['L1']}_L{c['L2']}"]=c['cosine']
                wc.writerow({'iter':it,**c})
            rr.update({k:float(v) for k,v in zip(coeff_names,C.ravel())})
            if raw_log_fields:
                C_raw=basis_transform.coeff_to_raw(C)
                rr.update({k:float(v) for k,v in zip(raw_log_fields,C_raw.ravel())})
            wh.writerow(rr); fh.flush(); fd.flush(); fc.flush()

            if it==1 or it%a.validate_every==0 or it==a.niter:
                law=AffineSizeLaw(C,bases,basis_transform)
                rows=evaluate_sizes(
                    a.model,sizes,law,
                    seeds=tuple(int(z) for z in a.val_seeds.split(',')),
                    nsamp=a.val_nsamp,ntherm=a.val_ntherm,skip=a.skip,
                    refresh=a.refresh,npairs=a.val_npairs,global_prob=a.global_prob,
                )
                meanE=float(np.mean([r['E_per_site'] for r in rows]))
                vr={'iter':it,'mean_E_per_site':meanE}
                vr.update({k:float(v) for k,v in zip(coeff_names,C.ravel())})
                if raw_log_fields:
                    C_raw=basis_transform.coeff_to_raw(C)
                    vr.update({k:float(v) for k,v in zip(raw_log_fields,C_raw.ravel())})
                wv.writerow(vr); fv.flush()
                print(json.dumps({
                    'iter':it,'mean_E_per_site':meanE,'sizes':rows,
                    'mean_gradient_cosine':diag_data['mean_gradient_cosine'],
                }))
                if meanE<best_E:
                    best_E=meanE; best_C=C.copy(); best_iter=it
                    best_diag={
                        'sr_metric_condition':diag_data['sr_metric_condition'],
                        'selected_hrel':diag_data['selected_hrel'],
                        'adaptive_fd_update_skipped':diag_data['adaptive_fd_update_skipped'],
                        'trust_scale':diag_data['trust_scale'],
                        'max_physical_step':diag_data['max_physical_step'],
                        'sr_metric_min_eig':diag_data['sr_metric_min_eig'],
                        'sr_metric_max_eig':diag_data['sr_metric_max_eig'],
                        'mean_gradient_cosine':diag_data['mean_gradient_cosine'],
                        'min_gradient_cosine':diag_data['min_gradient_cosine'],
                        'max_gradient_cosine':diag_data['max_gradient_cosine'],
                        'per_size':[
                            {k:(float(v) if isinstance(v,(float,np.floating)) else v)
                             for k,v in z.items()
                             if k in ('L','grad_norm','sr_contrib_norm','sr_contrib_projection_fraction','sr_contrib_cos_total')}
                            for z in diag_data['per_size']
                        ],
                    }

    best_raw=basis_transform.coeff_to_raw(best_C)
    last_raw=basis_transform.coeff_to_raw(C)
    result={
        'model':a.model,'sizes':sizes,'param_names':list(mod.PARAM_NAMES),'bases':list(bases),
        'basis_transform':basis_transform.metadata(),
        'adaptive_fd':{
            'hrel_list':hrel_candidates,'condition_max':a.adaptive_condition_max,
            'gradient_max':a.adaptive_gradient_max,'trust_radius':a.trust_radius,
        },
        'train_mask':train_mask.astype(int).tolist(),'trainable_coefficients':active_names,
        'n_trainable_coefficients':len(active_names),'best_iter':best_iter,
        'best_mean_E_per_site':best_E,
        # Public/interpretable coefficients remain in the original raw basis.
        'best_coeff':best_raw.tolist(),'last_coeff':last_raw.tolist(),
        'best_coeff_internal':best_C.tolist(),'last_coeff_internal':C.tolist(),
        'best_diagnostics':best_diag,
        'diagnostic_files':['history.csv','sr_diagnostics.csv','gradient_cosines.csv'],
    }
    (out/'best.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
