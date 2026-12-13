import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common.size_law import DirectParameters,AffineSizeLaw
from common.runner import load_model

def test_direct_and_foundation_share_model_builders():
    cases=[('chain',8,[.16,-.23,-.08]),('square',4,[1.03,.69,-.52]),('triangular',2,[2.8,-.3625,.2,-2.5,-.12])]
    for name,L,x in cases:
        mod=load_model(name);d=DirectParameters(np.array(x)).values(L,mod.n_sites(L));F1=mod.build_state(L,d)[0]
        C=np.asarray(x,float)[:,None];law=AffineSizeLaw(C,('1',));F2=mod.build_state(L,law.values(L,mod.n_sites(L)))[0]
        assert np.max(np.abs(F1-F2))<1e-13

if __name__=='__main__':test_direct_and_foundation_share_model_builders();print('PASS api')
