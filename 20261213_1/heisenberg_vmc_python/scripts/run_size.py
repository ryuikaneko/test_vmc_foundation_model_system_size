#!/usr/bin/env python3
"""Run one size through the same ParameterProvider -> evaluator path as foundation runs."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.runner import evaluate_provider,load_model
from common.size_law import DirectParameters

ap=argparse.ArgumentParser()
ap.add_argument('model',choices=['chain','square','triangular'])
ap.add_argument('--L',type=int,required=True)
ap.add_argument('--params',required=True,help='comma-separated parameters in model.PARAM_NAMES order')
ap.add_argument('--nsamp',type=int,default=1000);ap.add_argument('--ntherm',type=int,default=2000)
ap.add_argument('--skip',type=int,default=6);ap.add_argument('--refresh',type=int,default=24)
ap.add_argument('--seeds',default='11,23,37,51');ap.add_argument('--npairs',type=int,default=1024)
a=ap.parse_args();x=np.array([float(z) for z in a.params.split(',')]);mod=load_model(a.model)
if len(x)!=len(mod.PARAM_NAMES):raise SystemExit(f'expected {mod.PARAM_NAMES}')
provider=DirectParameters(x)
r=evaluate_provider(a.model,a.L,provider,seeds=tuple(map(int,a.seeds.split(','))),
                    nsamp=a.nsamp,ntherm=a.ntherm,skip=a.skip,refresh=a.refresh,npairs=a.npairs)
print(json.dumps(r,indent=2))
