#!/usr/bin/env python3
"""Model-agnostic fixed-parameter probe of foundation-SR size interactions.

The probe sets eta=0, so coefficients do not move.  It repeats sampling with
independent seeds and records per-size gradient norms, pairwise gradient
cosines, SR contribution fractions, and metric conditioning.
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

from common.foundation_sr import build_train_mask, foundation_sr_step
from common.runner import load_model
from common.size_law import fit_parameter_basis_transform


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=['chain','square','triangular'])
    ap.add_argument('--sizes',required=True,help='comma-separated L values')
    ap.add_argument('--bases',required=True)
    ap.add_argument('--coeff-json',required=True,help='RAW-basis coefficients')
    ap.add_argument('--basis-transform',choices=['none','center-normalize','orthonormal'],default='none')
    mg=ap.add_mutually_exclusive_group()
    mg.add_argument('--train-mask-json',default=None)
    mg.add_argument('--train-bases-json',default=None)
    ap.add_argument('--seeds',default='1201,2303,3407,4513')
    ap.add_argument('--diag',type=float,default=0.05)
    ap.add_argument('--hrel',type=float,default=2e-4)
    ap.add_argument('--nsamp',type=int,default=180)
    ap.add_argument('--ntherm',type=int,default=300)
    ap.add_argument('--skip',type=int,default=4)
    ap.add_argument('--refresh',type=int,default=24)
    ap.add_argument('--global-prob',type=float,default=0.2)
    ap.add_argument('--out',default='foundation_gradient_probe.csv')
    ap.add_argument('--json-out',default=None)
    a=ap.parse_args()

    mod=load_model(a.model)
    sizes=[int(x) for x in a.sizes.split(',')]
    bases=tuple(a.bases.split(','))
    C_raw=np.asarray(json.loads(a.coeff_json),float)
    if C_raw.shape != (len(mod.PARAM_NAMES),len(bases)):
        raise SystemExit(f'coeff shape must be {(len(mod.PARAM_NAMES),len(bases))}, got {C_raw.shape}')
    mask=build_train_mask(mod.PARAM_NAMES,bases,a.train_mask_json,a.train_bases_json)
    transform=fit_parameter_basis_transform(
        bases,sizes,mod.PARAM_NAMES,mask,mod.n_sites,a.basis_transform
    )
    C=transform.coeff_from_raw(C_raw)
    seeds=[int(x) for x in a.seeds.split(',')]
    rows=[]
    detail=[]
    sampler_kw=dict(
        nsamp=a.nsamp,ntherm=a.ntherm,skip=a.skip,
        refresh=a.refresh,global_prob=a.global_prob,
    )
    for rep,seed in enumerate(seeds,1):
        _,train,d=foundation_sr_step(
            a.model,sizes,C.copy(),bases,mask,seed,a.diag,0.0,sampler_kw,a.hrel,transform
        )
        row={
            'replicate':rep,'seed':seed,
            'mean_gradient_cosine':d['mean_gradient_cosine'],
            'min_gradient_cosine':d['min_gradient_cosine'],
            'max_gradient_cosine':d['max_gradient_cosine'],
            'total_gradient_norm':d['total_gradient_norm'],
            'total_update_norm':d['total_update_norm'],
            'sr_metric_min_eig':d['sr_metric_min_eig'],
            'sr_metric_max_eig':d['sr_metric_max_eig'],
            'sr_metric_condition':d['sr_metric_condition'],
            'basis_transform':a.basis_transform,
        }
        for z in d['per_size']:
            L=z['L']
            row[f'grad_norm_L{L}']=z['grad_norm']
            row[f'contrib_fraction_L{L}']=z['sr_contrib_projection_fraction']
            row[f'contrib_cos_L{L}']=z['sr_contrib_cos_total']
        for c in d['gradient_cosines']:
            row[f"cos_L{c['L1']}_L{c['L2']}"]=c['cosine']
        rows.append(row)
        detail.append({
            'replicate':rep,'seed':seed,
            'train':[(int(t[0]),float(t[1]),float(t[2])) for t in train],
            'summary':row,
        })

    fields=['replicate','seed']+sorted(set().union(*[set(r)-{'replicate','seed'} for r in rows]))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    if a.json_out:
        jp=Path(a.json_out); jp.parent.mkdir(parents=True,exist_ok=True)
        jp.write_text(json.dumps(detail,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
