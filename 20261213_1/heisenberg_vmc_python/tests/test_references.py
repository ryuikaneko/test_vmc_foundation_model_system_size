from pathlib import Path
import math
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
REF=ROOT/'references'


def main():
    # Chain exact constants/scaling columns.
    c=pd.read_csv(REF/'chain_exact_finite.csv')
    Lc=c['L'].to_numpy(float)
    assert np.all(np.isfinite(1/Lc**2))
    assert np.all(np.isfinite(1/np.log(Lc)))
    tl=pd.read_csv(REF/'thermodynamic_limits.csv')
    ebethe=float(tl[(tl.model=='chain')&(tl.quantity=='E_per_site')].iloc[0].value)
    assert abs(ebethe-(0.25-math.log(2)))<1e-14
    aff=float(tl[(tl.model=='chain')&(tl.quantity=='Svec_pi_over_logL_3_2')].iloc[0].value)
    assert abs(aff-4/(2*np.pi)**1.5)<1e-14

    # Finite-L Bethe solver must reproduce the ED energies at all checked ED sizes.
    from chain.bethe import solve_ground_state
    b=pd.read_csv(REF/'chain_bethe_finite.csv')
    for _,row in c.iterrows():
        got=solve_ground_state(int(row.L))['E_per_site']
        assert abs(got-float(row.E_per_site))<5e-12
        tab=float(b[b.L==int(row.L)].iloc[0].E_per_site)
        assert abs(tab-float(row.E_per_site))<5e-12
    assert abs(float(b.iloc[-1].E_per_site)-ebethe) < abs(float(b.iloc[0].E_per_site)-ebethe)
    assert float(b.residual_max.max()) < 5e-10

    # Square Sandvik observable convention and finite-size variables.
    q=pd.read_csv(REF/'square_sandvik_2026_periodic.csv')
    assert np.allclose(q.Mz2_classical1_SU2,(4/3)*q.ms2_vector)
    # Canonical plot is 3<Mz^2>/S^2 = 4*m_s^2.
    assert np.allclose(3*q.Mz2_classical1_SU2,4*q.ms2_vector)
    assert abs(4*0.307447**2-0.378094631236)<1e-14
    assert np.allclose(q.x_energy_Nm3_2,1/q.L.to_numpy(float)**3)
    assert np.allclose(q.x_order_Nm1_2,1/q.L.to_numpy(float))

    # Triangular energy points must carry a family label.
    t=pd.read_csv(REF/'triangular_finite_energy.csv')
    assert t.family.notna().all() and (t.family.str.len()>0).all()
    assert np.allclose(t.x_energy_Nm3_2,t.N.to_numpy(float)**-1.5)
    r=t[(t.method=='ED')&(t.N==12)].iloc[0]
    assert abs(float(r.Mz2_same_convention)-0.8860257334420377)<1e-14
    assert float(r.S2_same_convention)==0.0

    # Triangular corrected 3<Mz^2> literature convention.
    m=pd.read_csv(REF/'triangular_three_Mz2_literature.csv')
    exact36=m[m.method=='Exact N=36 (Capriotti Table II)'].iloc[0]
    assert abs(float(exact36.three_Mz2)-0.7394)<1e-14
    cap=m[(m.method=='Capriotti GFMC+SR(p=7)')&(m.N==36)].iloc[0]
    assert abs(float(cap.three_Mz2)-0.7512)<1e-14
    white=m[m.method=='White-Chernyshev DMRG'].iloc[0]
    assert abs(float(white.three_Mz2)-0.410**2)<1e-14
    vitl=m[(m.method=='Viteritti ViT sqrt(2)-corrected')&(m.kind=='thermodynamic_limit')].iloc[0]
    assert abs(float(vitl.three_Mz2)-8*0.148**2)<1e-14
    assert abs(float(vitl.three_Mz2_err)-16*0.148*0.001)<1e-14
    vd=m[(m.method=='Viteritti ViT sqrt(2)-corrected')&(m.kind=='finite_digitized_corrected')]
    assert set(vd.L.astype(int))=={18,24,30,42}
    assert np.allclose(vd.three_Mz2,8*vd.M_oneQ_published**2)
    assert np.allclose(vd.x_inv_sqrt_N,1/vd.L)
    print('PASS references')

if __name__=='__main__': main()
