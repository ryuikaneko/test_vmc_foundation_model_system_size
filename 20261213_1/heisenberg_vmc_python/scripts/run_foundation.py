#!/usr/bin/env python3
"""Evaluate one shared size-law across sizes using the exact run_size.py path."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.size_law import AffineSizeLaw
from common.runner import evaluate_sizes

ap=argparse.ArgumentParser()
ap.add_argument('model',choices=['chain','square','triangular'])
ap.add_argument('--sizes',required=True)
ap.add_argument('--coeff-json',required=True,help='JSON 2D coefficient array [n_param,n_basis]')
ap.add_argument('--bases',required=True,help='comma list, e.g. 1,invL,invL2')
ap.add_argument('--nsamp',type=int,default=500);ap.add_argument('--ntherm',type=int,default=1000)
ap.add_argument('--skip',type=int,default=6);ap.add_argument('--refresh',type=int,default=24)
ap.add_argument('--npairs',type=int,default=1024);ap.add_argument('--seeds',default='11,23')
a=ap.parse_args()
law=AffineSizeLaw(np.asarray(json.loads(a.coeff_json),float),tuple(a.bases.split(',')))
sizes=[int(x) for x in a.sizes.split(',')]
rows=evaluate_sizes(a.model,sizes,law,seeds=tuple(map(int,a.seeds.split(','))),
                    nsamp=a.nsamp,ntherm=a.ntherm,skip=a.skip,refresh=a.refresh,npairs=a.npairs)
for r in rows: print(json.dumps(r))
