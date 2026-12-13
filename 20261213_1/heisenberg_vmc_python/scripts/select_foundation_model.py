#!/usr/bin/env python3
"""Automatically select a size-law model on held-out validation sizes.

Two search modes are available.

``global-subsets``
    Exhaustively optimize every nonempty subset of the requested basis library.
    The constant basis is available but *not compulsory*, so pure laws such as
    ``a/L`` and ``a log(L)/L`` are compared fairly.

``parameter-wise-stepwise`` (recommended)
    Start from a constant law for every variational parameter, then compare the
    continued current model (``stay``) with all one-edit sparse-support
    neighbors: add, drop, or swap one basis term for one parameter.  The swap
    move makes a pure decaying law reachable directly from the constant start.

The historical name ``parameter-wise-forward`` is accepted as an alias for the
corrected stepwise search.

Candidates are selected by held-out validation energy.  If several candidates
are statistically indistinguishable from the numerical best, the simplest is
chosen, with constant coefficients preferred as an equal-complexity tie-break.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from common.model_selection import (
    CORE_BASIS_LIBRARY,
    choose_simplest_within_error,
    full_constant_mask,
    generate_global_basis_candidates,
    mean_energy_and_sem,
    normalize_library,
    raw_coeff_for_bases,
    candidate_id,
    selection_record,
    parameterwise_stepwise_moves,
    within_selection_band,
)
from common.runner import evaluate_sizes, load_model
from common.size_law import AffineSizeLaw, BASIS


def parse_ints(s): return [int(x) for x in str(s).split(',') if str(x).strip()]
def parse_floats(s): return [float(x) for x in str(s).split(',') if str(x).strip()]


def run_optimizer(a,bases,C_raw,outdir,mask=None,seed_offset=0,niter_override=None):
    cmd=[
        sys.executable,str(ROOT/'scripts'/'optimize_foundation.py'),a.model,
        '--sizes',','.join(map(str,a.train_sizes)),
        '--bases',','.join(bases),
        '--coeff-json',json.dumps(np.asarray(C_raw,float).tolist(),separators=(',',':')),
        '--basis-transform',a.basis_transform,
        '--niter',str(a.niter if niter_override is None else niter_override),
        '--eta',str(a.eta),'--diag',str(a.diag),'--hrel',str(a.hrel),
        '--nsamp',str(a.nsamp),'--ntherm',str(a.ntherm),'--skip',str(a.skip),
        '--refresh',str(a.refresh),'--global-prob',str(a.global_prob),
        '--seed',str(a.seed+seed_offset),'--validate-every',str(a.validate_every),
        '--val-nsamp',str(a.train_val_nsamp),'--val-ntherm',str(a.train_val_ntherm),
        '--val-npairs',str(a.train_val_npairs),'--val-seeds',a.train_val_seeds,
        '--out',str(outdir),
    ]
    if a.adaptive_hrel_list is not None:
        cmd += ['--adaptive-hrel-list',a.adaptive_hrel_list,
                '--adaptive-condition-max',str(a.adaptive_condition_max),
                '--adaptive-gradient-max',str(a.adaptive_gradient_max)]
    if a.trust_radius is not None:
        cmd += ['--trust-radius',str(a.trust_radius)]
    if mask is not None:
        cmd += ['--train-mask-json',json.dumps(np.asarray(mask,dtype=int).tolist(),separators=(',',':'))]
    proc=subprocess.run(cmd,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (outdir/'optimizer_stdout.txt').write_text(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f'optimizer failed for {outdir.name}; see {outdir/"optimizer_stdout.txt"}')
    return json.loads((outdir/'best.json').read_text())


def validate_candidate(a,best):
    # best_coeff is always exported in the interpretable raw basis.
    law=AffineSizeLaw(np.asarray(best['best_coeff'],float),tuple(best['bases']))
    rows=evaluate_sizes(
        a.model,a.val_sizes,law,seeds=tuple(parse_ints(a.val_seeds)),
        nsamp=a.val_nsamp,ntherm=a.val_ntherm,skip=a.skip,refresh=a.refresh,
        npairs=a.val_npairs,global_prob=a.global_prob,
    )
    mean,sem=mean_energy_and_sem(rows)
    return rows,mean,sem


def write_summary(out,records,chosen,best_energy,eligible,config):
    (out/'selection.json').write_text(json.dumps({
        'config':config,'chosen_model':chosen,'numerical_best_model':best_energy,
        'eligible_within_error_band':[r['name'] for r in eligible],
        'candidates':records,
    },indent=2)+'\n')
    fields=[
        'name','bases','n_basis','n_trainable_coefficients',
        'n_nonconstant_trainable_coefficients','n_parameters_without_constant',
        'best_train_mean_E_per_site','validation_mean_E_per_site','validation_sem',
        'best_iter','selected','numerical_best'
    ]
    with (out/'model_selection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in sorted(records,key=lambda z:(z['validation_mean_E_per_site'],z['n_trainable_coefficients'])):
            w.writerow({
                'name':r['name'],'bases':','.join(r['bases']),'n_basis':r['n_basis'],
                'n_trainable_coefficients':r['n_trainable_coefficients'],
                'n_nonconstant_trainable_coefficients':r['n_nonconstant_trainable_coefficients'],
                'n_parameters_without_constant':r['n_parameters_without_constant'],
                'best_train_mean_E_per_site':r['best_train_mean_E_per_site'],
                'validation_mean_E_per_site':r['validation_mean_E_per_site'],
                'validation_sem':r['validation_sem'],'best_iter':r['best_iter'],
                'selected':int(r['name']==chosen['name']),
                'numerical_best':int(r['name']==best_energy['name']),
            })


def _active_union(full_bases,mask_full):
    return tuple(b for k,b in enumerate(full_bases) if np.any(mask_full[:,k]))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=['chain','square','triangular'])
    ap.add_argument('--train-sizes',required=True)
    ap.add_argument('--val-sizes',required=True,help='held-out sizes used only for model selection')
    ap.add_argument('--basis-library',default=','.join(CORE_BASIS_LIBRARY),
        help='candidate library. Constant 1 is made available, but candidates need not contain it')
    ap.add_argument('--include-invlogl',action='store_true',
        help='append 1/log(L) as an extended fairness/robustness candidate')
    ap.add_argument(
        '--mode',choices=['global-subsets','parameter-wise-stepwise','parameter-wise-forward'],
        default='parameter-wise-stepwise',
        help='parameter-wise-forward is a backward-compatible alias for corrected stepwise search'
    )
    ap.add_argument('--max-terms',type=int,default=None,
        help='global-subsets: maximum number of terms in one candidate')
    ap.add_argument('--max-forward-steps',type=int,default=8,
        help='maximum accepted/search steps for parameter-wise stepwise mode')
    ap.add_argument('--init-params',required=True,
        help='comma-separated physical starting values, one per variational parameter')
    ap.add_argument('--basis-transform',choices=['none','center-normalize','orthonormal'],default='orthonormal')
    ap.add_argument('--selection-sigma',type=float,default=1.0,
        help='simplicity band in combined validation SEMs; default 1 sigma')
    ap.add_argument('--niter',type=int,default=100)
    ap.add_argument('--base-niter',type=int,default=None,
        help='stepwise: iterations for initial constant-law burn-in; defaults to --niter')
    ap.add_argument('--eta',type=float,default=0.02)
    ap.add_argument('--diag',type=float,default=0.05); ap.add_argument('--hrel',type=float,default=2e-4)
    ap.add_argument('--adaptive-hrel-list',default=None,
        help='forward adaptive finite-difference candidates to optimize_foundation')
    ap.add_argument('--adaptive-condition-max',type=float,default=1e6)
    ap.add_argument('--adaptive-gradient-max',type=float,default=1.0)
    ap.add_argument('--trust-radius',type=float,default=None)
    ap.add_argument('--nsamp',type=int,default=500); ap.add_argument('--ntherm',type=int,default=1200)
    ap.add_argument('--skip',type=int,default=6); ap.add_argument('--refresh',type=int,default=24)
    ap.add_argument('--global-prob',type=float,default=0.2); ap.add_argument('--seed',type=int,default=301)
    ap.add_argument('--validate-every',type=int,default=10)
    ap.add_argument('--train-val-nsamp',type=int,default=1000); ap.add_argument('--train-val-ntherm',type=int,default=1500)
    ap.add_argument('--train-val-npairs',type=int,default=64,
        help='pair samples during optimizer checkpoint validation; energy selection does not need large S2 statistics')
    ap.add_argument('--train-val-seeds',default='11,23')
    ap.add_argument('--val-nsamp',type=int,default=2000); ap.add_argument('--val-ntherm',type=int,default=1800)
    ap.add_argument('--val-npairs',type=int,default=1024); ap.add_argument('--val-seeds',default='101,131,167,197')
    ap.add_argument('--out',default='foundation_model_selection')
    ap.add_argument('--dry-run',action='store_true',help='list candidate models without running VMC')
    a=ap.parse_args()

    a.train_sizes=parse_ints(a.train_sizes); a.val_sizes=parse_ints(a.val_sizes)
    mod=load_model(a.model); init=np.asarray(parse_floats(a.init_params),float)
    if init.shape != (len(mod.PARAM_NAMES),):
        raise SystemExit(f'--init-params needs {len(mod.PARAM_NAMES)} values {mod.PARAM_NAMES}, got {len(init)}')
    lib=list(normalize_library(a.basis_library.split(',')))
    if a.include_invlogl and 'invLogL' not in lib: lib.append('invLogL')
    unknown=[b for b in lib if b not in BASIS]
    if unknown: raise SystemExit(f'unknown basis names: {unknown}; available={tuple(BASIS)}')
    lib=tuple(lib)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)

    # A transformed active support cannot have more basis functions than there
    # are training sizes.  For sparse parameter-wise models this condition is
    # applied per parameter, not to the union of all bases.
    max_by_sizes=len(a.train_sizes) if a.basis_transform!='none' else len(lib)
    max_terms=min(a.max_terms or len(lib),max_by_sizes)
    mode='parameter-wise-stepwise' if a.mode=='parameter-wise-forward' else a.mode
    config={
        'model':a.model,'train_sizes':a.train_sizes,'val_sizes':a.val_sizes,
        'basis_library':list(lib),'mode':mode,'basis_transform':a.basis_transform,
        'selection_sigma':a.selection_sigma,'init_params':init.tolist(),
        'adaptive_fd':{'hrel_list':a.adaptive_hrel_list,'condition_max':a.adaptive_condition_max,
                       'gradient_max':a.adaptive_gradient_max,'trust_radius':a.trust_radius},
        'constant_preference_within_error_band':True,'base_niter':a.base_niter,
        'pure_nonconstant_candidates_allowed':True,
    }

    if mode=='global-subsets':
        specs=[{'bases':b,'mask':None} for b in generate_global_basis_candidates(lib,max_terms)]
        if a.dry_run:
            print(json.dumps({'config':config,'candidates':[list(s['bases']) for s in specs]},indent=2)); return
        records=[]
        for i,spec in enumerate(specs):
            bases=tuple(spec['bases']); name=candidate_id(bases)
            cdir=out/name; cdir.mkdir(parents=True,exist_ok=True)
            C=raw_coeff_for_bases(
                mod.PARAM_NAMES,bases,init,train_sizes=a.train_sizes,n_sites_fn=mod.n_sites
            )
            best=run_optimizer(a,bases,C,cdir,seed_offset=100000*i)
            rows,mean,sem=validate_candidate(a,best)
            rec=selection_record(name,best,rows,mean,sem); records.append(rec)
            (cdir/'validation_holdout.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps({'candidate':name,'validation_mean_E_per_site':mean,'validation_sem':sem}))
        chosen,best_energy,eligible=choose_simplest_within_error(records,a.selection_sigma)

    else:
        full_bases=tuple(lib)
        current_mask=full_constant_mask(mod.PARAM_NAMES,full_bases)
        records=[]; current_record=None; current_best=None
        for step in range(a.max_forward_steps+1):
            if step==0:
                moves=[('constant',None,current_mask.copy())]
            else:
                # Fair comparison: stay and every one-edit neighbor receive the
                # same additional optimization budget.
                moves=[('stay',None,current_mask.copy())] + parameterwise_stepwise_moves(
                    mod.PARAM_NAMES,full_bases,current_mask
                )
            step_records=[]
            for j,(move_name,move,mask_full) in enumerate(moves):
                if a.basis_transform!='none' and int(mask_full.sum(axis=1).max())>len(a.train_sizes):
                    continue
                bases=_active_union(full_bases,mask_full)
                idx=[full_bases.index(b) for b in bases]
                mask=mask_full[:,idx]
                source=current_best if current_best is not None else None
                C=raw_coeff_for_bases(
                    mod.PARAM_NAMES,bases,init,source=source,
                    train_sizes=a.train_sizes,n_sites_fn=mod.n_sites,mask=mask
                )
                name=f'step{step:02d}__{move_name}__{candidate_id(bases,mask)}'
                if a.dry_run:
                    step_records.append({
                        'name':name,'bases':list(bases),'mask':mask.astype(int).tolist(),
                        'move':move,
                    }); continue
                cdir=out/name; cdir.mkdir(parents=True,exist_ok=True)
                best=run_optimizer(
                    a,bases,C,cdir,mask=mask,
                    seed_offset=100000*step+5000*j,
                    niter_override=(a.base_niter if step==0 and a.base_niter is not None else None)
                )
                rows,mean,sem=validate_candidate(a,best)
                rec=selection_record(name,best,rows,mean,sem,mask)
                rec['full_mask']=mask_full.astype(int).tolist(); rec['move']=move
                records.append(rec); step_records.append(rec)
                (cdir/'validation_holdout.json').write_text(json.dumps(rows,indent=2)+'\n')
                print(json.dumps({'candidate':name,'validation_mean_E_per_site':mean,'validation_sem':sem}))
            if a.dry_run:
                print(json.dumps({'config':config,'step':step,'candidates':step_records},indent=2)); return
            if step==0:
                current_record=step_records[0]
                current_best={'bases':current_record['bases'],'best_coeff':current_record['best_coeff']}
                continue

            stay_record=next(r for r in step_records if r['move'] is None)
            step_chosen,step_best,_=choose_simplest_within_error(step_records,a.selection_sigma)
            # The common simplicity rule already decides between stay, drops,
            # swaps and additions.  Stop only when it explicitly chooses stay.
            # A statistically tied *simpler drop* is therefore allowed to win.
            if step_chosen['move'] is None:
                current_record=stay_record
                current_best={'bases':current_record['bases'],'best_coeff':current_record['best_coeff']}
                break
            current_record=step_chosen
            current_mask=np.asarray(current_record['full_mask'],dtype=bool)
            current_best={'bases':current_record['bases'],'best_coeff':current_record['best_coeff']}

        chosen=current_record
        best_energy=min(records,key=lambda r:r['validation_mean_E_per_site'])
        eligible=[r for r in records if within_selection_band(r,best_energy,a.selection_sigma)]

    write_summary(out,records,chosen,best_energy,eligible,config)
    print(json.dumps({
        'selected':chosen['name'],'selected_bases':chosen['bases'],
        'validation_mean_E_per_site':chosen['validation_mean_E_per_site'],
        'validation_sem':chosen['validation_sem'],'numerical_best':best_energy['name']
    },indent=2))


if __name__=='__main__': main()
