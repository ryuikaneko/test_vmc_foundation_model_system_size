import os,sys,math,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import pfaffian as new
from common import jastrow as jas
from common import vmc
from chain import model as chain

def test_pf_squared_equals_det():
    rng=np.random.default_rng(123)
    for n in (4,8,12):
        A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));A=A-A.T
        la,ph=new.pfaffian_logphase(A);z=math.exp(la)*ph
        assert abs(z*z-np.linalg.det(A))/max(1.0,abs(np.linalg.det(A)))<1e-10

def test_scaled_pf_stays_finite_in_log():
    rng=np.random.default_rng(7);A=rng.normal(size=(8,8));A=A-A.T;A=A.astype(complex)*1e100
    la,ph=new.pfaffian_logphase(A)
    assert np.isfinite(la) and abs(abs(ph)-1)<1e-12 and la>700

def test_ratio_update_matches_refresh():
    F,V,b,J,oc,os,beta=chain.build_state(12,[0.1176695148,-0.2671209073,-0.0583099466])
    sp=np.array([1,-1]*6,np.int8);orb=new.init_orbitals(sp);la,ph,Ai,G=new.refresh_log_state(F,orb)
    p,q=0,1;r=new.pf_ratio_two_spin_flip(F,Ai,G,orb,sp,p,q);rr=new.accept_two_spin_flip(F,Ai,G,orb,sp,p,q);la2,ph2=new.update_log_state(la,ph,rr)
    sp[p]*=-1;sp[q]*=-1;orb2=new.init_orbitals(sp);lar,phr,Air,Gr=new.refresh_log_state(F,orb2)
    assert abs(r-rr)<1e-9
    assert abs(la2-lar)<1e-8
    assert abs(ph2-phr)<1e-8
    assert np.max(np.abs(Ai-Air))<1e-7

def test_log_derivative_trace_identity():
    rng=np.random.default_rng(8);n=8;m=16
    F=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m));F=F-F.T
    dF=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m));dF=dF-dF.T
    sp=np.array([1,-1]*4,np.int8);orb=new.init_orbitals(sp);la,ph,Ai,G=new.refresh_log_state(F,orb);h=1e-6
    lp,pp=new.pfaffian_logphase(new.build_selected_matrix(F+h*dF,orb));lm,pm=new.pfaffian_logphase(new.build_selected_matrix(F-h*dF,orb))
    rp=new.relative_amplitude(lp,pp,la,ph);rm=new.relative_amplitude(lm,pm,la,ph);fd=(rp-rm)/(2*h)
    tr=new.log_derivative_dF(Ai,orb,dF)
    assert abs(fd-tr)<5e-5

if __name__=='__main__':
    for name,obj in sorted(globals().items()):
        if name.startswith('test_') and callable(obj):obj();print('PASS',name)
