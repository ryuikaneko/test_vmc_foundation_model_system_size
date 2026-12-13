#!/usr/bin/env python3
"""Quantity-aware finite-size plots.

Never reuses the energy scaling variable for quantities whose leading finite-size
law is not known to be the same. Literature points are overlaid only after
observable conventions are made compatible.
"""
from __future__ import annotations
import argparse, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'references'

def col(df,*names):
    for n in names:
        if n in df.columns:return np.asarray(df[n],float)
    raise KeyError(names)

def errcol(df,*names):
    for n in names:
        if n in df.columns:return np.asarray(df[n],float)
    return None

def savefig(out,name):
    plt.tight_layout();plt.savefig(out/name,dpi=180);plt.close()

def plot_chain(df,out):
    L=col(df,'L');N=L
    E=col(df,'E_per_site');Ee=errcol(df,'E_per_site_err','E_sem','E_per_site_sem')
    ref=pd.read_csv(REF/'chain_exact_finite.csv')
    bethe=pd.read_csv(REF/'chain_bethe_finite.csv')
    # Energy: CFT leading 1/L^2.
    x=L**-2; xr=ref.L.to_numpy(float)**-2
    e0=0.25-math.log(2)
    plt.errorbar(x,E,yerr=Ee,fmt='o',label='VMC');plt.plot(bethe.L.to_numpy(float)**-2,bethe.E_per_site,'.',ms=4,label='Bethe finite L');plt.plot(xr,ref.E_per_site,'s',mfc='none',label='ED finite L')
    # Leading CFT guide with the exact Bethe intercept. Marginal-log corrections
    # are intentionally not hidden in an overfitted polynomial.
    a=float(np.dot(xr,ref.E_per_site.to_numpy(float)-e0)/np.dot(xr,xr))
    xx=np.linspace(0,max(xr)*1.03,200);plt.plot(xx,e0+a*xx,'--',lw=1,label=r'exact leading $1/L^2$ guide')
    plt.plot([0],[e0],'*',ms=11,label='Bethe TL');plt.xlabel(r'$1/L^2$');plt.ylabel(r'$E/L$');plt.legend();savefig(out,'energy_scaling.png')
    # V-score: no universal 1/L^2 law; diagnostic only.
    v=col(df,'vscore');ve=errcol(df,'vscore_err','vscore_sem')
    plt.errorbar(1/N,v,yerr=ve,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$1/N$');plt.ylabel('V-score');savefig(out,'vscore_scaling.png')
    # S_tot^2: raw against N, plus intensive diagnostic. Do not fit raw S2 to 1/L.
    if any(k in df.columns for k in ('S2','S_tot2')):
        s=col(df,'S2','S_tot2');se=errcol(df,'S2_sem','S2_err')
        plt.errorbar(N,s,yerr=se,fmt='o');plt.axhline(0,ls='--',lw=1,label='exact singlet');plt.xlabel(r'$N=L$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle$');plt.legend();savefig(out,'S2_raw_vs_N.png')
        plt.errorbar(1/L,s/N,yerr=None if se is None else se/N,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$1/L$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle/N$');savefig(out,'S2_per_site_scaling.png')
    # Diagonal staggered magnetization: exact critical scaling ~ (ln L)^(3/2)/L.
    if 'Mz2' in df or 'Mz2_classical1' in df:
        m=3.0*col(df,'Mz2','Mz2_classical1');me=errcol(df,'Mz2_sem','Mz2_err');me=None if me is None else 3.0*me
        xm=(np.log(L)**1.5)/L
        plt.errorbar(xm,m,yerr=me,fmt='o',label='VMC')
        Lr=ref.L.to_numpy(float);xmr=(np.log(Lr)**1.5)/Lr;yr=3.0*ref.Mz2_classical1.to_numpy(float)
        plt.plot(xmr,yr,'s',label='exact finite L')
        aa=float(np.dot(xmr,yr)/np.dot(xmr,xmr));xx=np.linspace(0,max(xmr)*1.03,200);plt.plot(xx,aa*xx,'--',lw=1,label='exact leading-log guide')
        plt.plot([0],[0],'*',ms=10,label='TL');plt.xlabel(r'$(\ln L)^{3/2}/L$');plt.ylabel(r'$3\langle M_z^2\rangle$');plt.legend();savefig(out,'three_Mz2_scaling.png')
    # Vector structure factor normalized by logarithm.
    if 'SQ' in df or 'Svec_pi' in df:
        sq=col(df,'SQ','Svec_pi');sqe=errcol(df,'SQ_sem','Svec_pi_err'); y=sq/(np.log(L)**1.5); ye=None if sqe is None else sqe/(np.log(L)**1.5)
        xx=1/np.log(L);Lr=ref.L.to_numpy(float)
        plt.errorbar(xx,y,yerr=ye,fmt='o',label='VMC')
        plt.plot(1/np.log(Lr),ref.Svec_pi_over_logL_3_2,'s',label='exact finite L')
        c=4/(2*np.pi)**1.5;plt.plot([0],[c],'*',ms=11,label='Affleck asymptotic')
        plt.xlabel(r'$1/\ln L$');plt.ylabel(r'$S(\pi)/(\ln L)^{3/2}$');plt.legend();savefig(out,'S_pi_log_scaling.png')

def plot_square(df,out):
    L=col(df,'L');N=L*L;E=col(df,'E_per_site');Ee=errcol(df,'E_sem','E_per_site_err')
    q=pd.read_csv(REF/'square_sandvik_2026_periodic.csv');ed=pd.read_csv(REF/'square_exact_L4.csv')
    x=N**-1.5
    e0=-0.669441857
    plt.errorbar(x,E,yerr=Ee,fmt='o',label='VMC');plt.plot(q.x_energy_Nm3_2,q.E_per_site,'.',label='Sandvik SSE finite L');plt.plot(ed.N.to_numpy(float)**-1.5,ed.E_per_site,'s',label='ED L=4')
    # Sandvik 2026 Eq. (17a): e(L)=e0-e3/L^3+e4/L^4+..., with
    # e3=2.38493 and e4=3.8058 from the independently extrapolated low-energy parameters.
    Lg=np.linspace(12,120,300); eg=e0-2.38493/Lg**3+3.8058/Lg**4
    plt.plot(Lg**-3,eg,'--',lw=1,label='chiral-PT leading corrections')
    plt.plot([0],[e0],'*',ms=11,label='SSE TL')
    plt.xlabel(r'$N^{-3/2}=L^{-3}$');plt.ylabel(r'$E/N$');plt.legend();savefig(out,'energy_scaling.png')
    v=col(df,'vscore');ve=errcol(df,'vscore_sem','vscore_err');plt.errorbar(1/N,v,yerr=ve,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$1/N$');plt.ylabel('V-score');savefig(out,'vscore_scaling.png')
    s=col(df,'S2');se=errcol(df,'S2_sem');plt.errorbar(N,s,yerr=se,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$N$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle$');savefig(out,'S2_raw_vs_N.png')
    plt.errorbar(N**-.5,s/N,yerr=None if se is None else se/N,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$N^{-1/2}=1/L$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle/N$');savefig(out,'S2_per_site_scaling.png')
    # 3<Mz^2> in units where the classical vector ordered moment is one.
    # The code stores 4<(m_s^z)^2>, hence multiply by three. Sandvik stores
    # m_s^2=3<(m_s^z)^2>, so the same plotted quantity is 4*m_s^2.
    m=3.0*col(df,'Mz2','Mz2_classical1');me=errcol(df,'Mz2_sem');me=None if me is None else 3.0*me
    plt.errorbar(N**-.5,m,yerr=me,fmt='o',label='VMC')
    plt.plot(q.x_order_Nm1_2,4.0*q.ms2_vector,'.',label='Sandvik SSE finite L')
    plt.plot(ed.N.to_numpy(float)**-.5,3.0*ed.Mz2_classical1,'s',label='ED L=4')
    # Sandvik Eq. (17b): m_s^2(L)=m_s^2+a/L+mu log^gamma(L/xi)/L^2+... .
    ms2inf=0.307447**2; qq=q[q.L>=12];Lq=qq.L.to_numpy(float);yq=qq.ms2_vector.to_numpy(float)
    X=np.column_stack([1/Lq,np.log(Lq)**0.82/Lq**2]);coef=np.linalg.lstsq(X,yq-ms2inf,rcond=None)[0]
    Lg=np.linspace(12,120,300);ysg=ms2inf+coef[0]/Lg+coef[1]*np.log(Lg)**0.82/Lg**2
    plt.plot(1/Lg,4.0*ysg,'--',lw=1,label='Sandvik scaling-form guide')
    plt.plot([0],[4.0*ms2inf],'*',ms=11,label='SSE TL')
    plt.xlabel(r'$N^{-1/2}=1/L$');plt.ylabel(r'$3\langle M_z^2\rangle$ (classical-normalized)');plt.legend();savefig(out,'three_Mz2_scaling.png')

def plot_triangular(df,out):
    N=col(df,'N');E=col(df,'E_per_site');Ee=errcol(df,'E_sem','E_per_site_err');r=pd.read_csv(REF/'triangular_finite_energy.csv')
    x=N**-1.5;plt.errorbar(x,E,yerr=Ee,fmt='o',label='VMC, N=3L²')
    for meth,g in r.groupby('method'):
        plt.errorbar(g.x_energy_Nm3_2,g.E_per_site,yerr=pd.to_numeric(g.E_err,errors='coerce'),fmt='.',label=meth+' finite')
    tl=pd.read_csv(REF/'triangular_thermodynamic.csv')
    for _,row in tl.iterrows():
        plt.errorbar([0],[row.E_per_site],yerr=[row.E_err],fmt='*',ms=10,label=str(row.method)+' TL')
    plt.xlabel(r'$N^{-3/2}$');plt.ylabel(r'$E/N$');plt.legend();savefig(out,'energy_scaling.png')
    v=col(df,'vscore');ve=errcol(df,'vscore_sem','vscore_err');plt.errorbar(1/N,v,yerr=ve,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$1/N$');plt.ylabel('V-score');savefig(out,'vscore_scaling.png')
    s=col(df,'S2');se=errcol(df,'S2_sem');plt.errorbar(N,s,yerr=se,fmt='o',label='VMC')
    sr=pd.read_csv(REF/'triangular_capriotti1999_sr.csv');plt.errorbar(sr.N,sr.S2_SR_p7,yerr=sr.S2_err,fmt='s',label='GFMC+SR(p=7), 1999')
    plt.axhline(0,ls='--',lw=1,label='exact singlet');plt.xlabel(r'$N$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle$');plt.legend();savefig(out,'S2_raw_vs_N.png')
    plt.errorbar(N**-.5,s/N,yerr=None if se is None else se/N,fmt='o');plt.axhline(0,ls='--',lw=1);plt.xlabel(r'$N^{-1/2}$');plt.ylabel(r'$\langle S_{\rm tot}^2\rangle/N$');savefig(out,'S2_per_site_scaling.png')
    # Triangular 120-degree order: the stored diagonal Mz2 contains both spatial
    # quadratures of the complex +Q amplitude and uses sp=2Sz.  The quantity
    # 3<Mz^2> normalized by S^2=(1/2)^2 and counting both +/-Q Bragg peaks is
    # therefore (3/2)*Mz2_stored.  For an SU(2)-symmetric state this equals the
    # usual classical-normalized squared vector order parameter.
    m=1.5*col(df,'Mz2','Mz2_classical1');me=errcol(df,'Mz2_sem');me=None if me is None else 1.5*me
    plt.errorbar(N**-.5,m,yerr=me,fmt='o',label='VMC: corrected $3M_z^2$')

    mr=pd.read_csv(REF/'triangular_three_Mz2_literature.csv')
    fin=mr[mr.kind=='finite_tabulated']
    for meth,g in fin.groupby('method'):
        yerr=pd.to_numeric(g.three_Mz2_err,errors='coerce').to_numpy(float)
        if np.all(np.isnan(yerr)): yerr=None
        plt.errorbar(g.x_inv_sqrt_N,g.three_Mz2,yerr=yerr,fmt='s',mfc='none',label=str(meth))
    dig=mr[mr.kind=='finite_digitized_corrected']
    for meth,g in dig.groupby('method'):
        plt.plot(g.x_inv_sqrt_N,g.three_Mz2,'^',mfc='none',label=str(meth))
    tlm=mr[mr.kind=='thermodynamic_limit']
    markers=['*','D','P','X']
    for k,(_,row) in enumerate(tlm.iterrows()):
        err=float(row.three_Mz2_err) if pd.notna(row.three_Mz2_err) else None
        plt.errorbar([0],[row.three_Mz2],yerr=None if err is None else [err],fmt=markers[k%len(markers)],ms=9,label=str(row.method)+' TL')
    plt.xlabel(r'$N^{-1/2}$')
    plt.ylabel(r'$3\langle M_z^2\rangle$ (classical-normalized)')
    plt.legend(fontsize=8);savefig(out,'three_Mz2_scaling.png')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',choices=['chain','square','triangular']);ap.add_argument('csv');ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);df=pd.read_csv(a.csv)
    {'chain':plot_chain,'square':plot_square,'triangular':plot_triangular}[a.model](df,out)
if __name__=='__main__':main()
