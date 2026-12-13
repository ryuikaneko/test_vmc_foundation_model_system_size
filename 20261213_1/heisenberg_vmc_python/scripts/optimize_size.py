#!/usr/bin/env python3
"""Optimize one lattice size with repeated stochastic-reconfiguration steps.

This is the training counterpart of scripts/run_size.py.  It uses the same
model.build_state -> common.vmc path and never forms an absolute Pfaffian.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.optimization import one_sr_step
from common.runner import load_model, evaluate_chains


def parse_vec(s: str) -> np.ndarray:
    return np.asarray([float(x) for x in s.split(',')], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['chain','square','triangular'])
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--params', required=True, help='initial comma-separated parameters in model.PARAM_NAMES order')
    ap.add_argument('--niter', type=int, default=100)
    ap.add_argument('--eta', type=float, default=0.03)
    ap.add_argument('--diag', type=float, default=0.03)
    ap.add_argument('--hrel', type=float, default=2e-4, help='legacy fixed relative finite-difference step for BdG parameters')
    ap.add_argument('--adaptive-hrel-list', default=None, help='optional comma-separated finite-difference candidates')
    ap.add_argument('--adaptive-condition-max', type=float, default=1e6)
    ap.add_argument('--adaptive-gradient-max', type=float, default=1.0)
    ap.add_argument('--trust-radius', type=float, default=None, help='optional L2 trust radius for the physical parameter update')
    ap.add_argument('--nsamp', type=int, default=800)
    ap.add_argument('--ntherm', type=int, default=1500)
    ap.add_argument('--skip', type=int, default=6)
    ap.add_argument('--refresh', type=int, default=24)
    ap.add_argument('--global-prob', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--validate-every', type=int, default=10)
    ap.add_argument('--val-nsamp', type=int, default=2000)
    ap.add_argument('--val-ntherm', type=int, default=2000)
    ap.add_argument('--val-seeds', default='11,23,37,51')
    ap.add_argument('--out', default='opt_size')
    a = ap.parse_args()

    mod = load_model(a.model)
    hrel_candidates = None if a.adaptive_hrel_list is None else [float(z) for z in a.adaptive_hrel_list.split(',') if z.strip()]
    x = parse_vec(a.params)
    if len(x) != len(mod.PARAM_NAMES):
        raise SystemExit(f'expected {mod.PARAM_NAMES}, got {len(x)} values')

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hist_path = out / 'history.csv'
    val_path = out / 'validation.csv'
    hist_fields = ['iter','seed','acceptance','E_train_per_site','selected_hrel','sr_metric_condition','adaptive_fd_update_skipped','trust_scale','applied_step_norm'] + list(mod.PARAM_NAMES)
    val_fields = ['iter','E_per_site','E_sem','vscore','vscore_sem','Mz2','Mz2_sem','SQ','SQ_sem','S2','S2_sem','acceptance'] + list(mod.PARAM_NAMES)

    with hist_path.open('w', newline='') as fh, val_path.open('w', newline='') as fv:
        wh = csv.DictWriter(fh, fieldnames=hist_fields); wh.writeheader()
        wv = csv.DictWriter(fv, fieldnames=val_fields); wv.writeheader()

        best_x = x.copy(); best_E = np.inf; best_iter = 0
        for it in range(1, a.niter + 1):
            seed = a.seed + 1009 * it
            x, info = one_sr_step(
                a.model, a.L, x, seed=seed, diag=a.diag, eta=a.eta,
                nsamp=a.nsamp, ntherm=a.ntherm, skip=a.skip,
                refresh=a.refresh, global_prob=a.global_prob,
                hrel=a.hrel, hrel_candidates=hrel_candidates,
                adaptive_condition_max=a.adaptive_condition_max,
                adaptive_gradient_max=a.adaptive_gradient_max, trust_radius=a.trust_radius,
            )
            row = dict(iter=it, seed=seed, acceptance=float(info['acc']),
                       E_train_per_site=float(np.real(info['E']).mean()/mod.n_sites(a.L)),
                       selected_hrel=info['selected_hrel'],sr_metric_condition=info['sr_metric_condition'],
                       adaptive_fd_update_skipped=int(info['adaptive_fd_update_skipped']),
                       trust_scale=info['trust_scale'],applied_step_norm=info['applied_step_norm'])
            row.update({k: float(v) for k,v in zip(mod.PARAM_NAMES,x)})
            wh.writerow(row); fh.flush()

            if it == 1 or it % a.validate_every == 0 or it == a.niter:
                vr = evaluate_chains(
                    a.model, a.L, x,
                    seeds=tuple(int(z) for z in a.val_seeds.split(',')),
                    nsamp=a.val_nsamp, ntherm=a.val_ntherm,
                    skip=a.skip, refresh=a.refresh,
                    global_prob=a.global_prob,
                )
                vrow = dict(iter=it, **{k:vr.get(k, np.nan) for k in ['E_per_site','E_sem','vscore','vscore_sem','Mz2','Mz2_sem','SQ','SQ_sem','S2','S2_sem','acceptance']})
                vrow.update({k: float(v) for k,v in zip(mod.PARAM_NAMES,x)})
                wv.writerow(vrow); fv.flush()
                if float(vr['E_per_site']) < best_E:
                    best_E = float(vr['E_per_site']); best_x = x.copy(); best_iter = it
                print(json.dumps({'iter':it,'validation':vrow}))

    final = {
        'model': a.model, 'L': a.L, 'param_names': list(mod.PARAM_NAMES),
        'best_iter': best_iter, 'best_E_per_site': best_E,
        'adaptive_fd': {'hrel_list':hrel_candidates,'condition_max':a.adaptive_condition_max,'gradient_max':a.adaptive_gradient_max,'trust_radius':a.trust_radius},
        'best_params': {k:float(v) for k,v in zip(mod.PARAM_NAMES,best_x)},
        'last_params': {k:float(v) for k,v in zip(mod.PARAM_NAMES,x)},
    }
    (out/'best.json').write_text(json.dumps(final, indent=2) + '\n')
    print(json.dumps(final, indent=2))

if __name__ == '__main__':
    main()
