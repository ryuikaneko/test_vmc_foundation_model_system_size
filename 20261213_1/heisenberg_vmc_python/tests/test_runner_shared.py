import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common.runner import evaluate_provider
from common.size_law import DirectParameters,AffineSizeLaw

def test_single_and_foundation_provider_same_path():
    x=np.array([0.16,-0.23,-0.08])
    direct=DirectParameters(x)
    law=AffineSizeLaw(x[:,None],('1',))
    kw=dict(seeds=(17,),ntherm=20,nsamp=10,skip=2,refresh=8,npairs=28)
    a=evaluate_provider('chain',8,direct,**kw); b=evaluate_provider('chain',8,law,**kw)
    for k in ('E_per_site','vscore','Mz2','SQ','S2','acceptance'):
        assert a[k]==b[k],(k,a[k],b[k])

if __name__=='__main__':
    test_single_and_foundation_provider_same_path();print('PASS runner_shared')
