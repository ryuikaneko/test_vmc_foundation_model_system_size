import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common.runner import load_model

def test_model_kernels_are_finite_antisymmetric():
    cases=[('chain',8,[.16,-.23,-.08]),('square',4,[1.03,.69,-.52]),('triangular',2,[2.8,-.3625,.2,-2.5,-.12])]
    for name,L,x in cases:
        mod=load_model(name);F,V,b,J,oc,os,beta=mod.build_state(L,x)
        assert F.shape==(2*mod.n_sites(L),2*mod.n_sites(L))
        assert np.all(np.isfinite(F)); assert np.max(np.abs(F+F.T))<1e-12
        assert np.all(np.isfinite(V)); assert np.max(np.abs(V-V.T))<1e-12
        assert len(J)==len(b)

if __name__=='__main__':test_model_kernels_are_finite_antisymmetric();print('PASS models')
