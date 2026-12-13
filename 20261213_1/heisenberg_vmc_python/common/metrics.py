from __future__ import annotations
import math
import numpy as np

def chain_sem(x):
    x=np.asarray(x,float)
    return float(x.std(ddof=1)/math.sqrt(len(x))) if len(x)>1 else float('nan')

def summarize_chains(rows):
    keys=rows[0].keys(); out={}
    for k in keys:
        vals=np.array([r[k] for r in rows],float)
        out[k]=float(vals.mean()); out[k+'_sem']=chain_sem(vals)
    return out
