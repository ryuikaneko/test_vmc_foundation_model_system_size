"""Model-selection helpers for size-conditioned variational laws.

Candidates are compared on held-out validation sizes.  The candidate library is
allowed to contain *pure decaying laws* such as ``1/L`` or ``log(L)/L``; a
constant term is available but is not mandatory.  When validation cannot
statistically distinguish models, the simpler law is selected and constant
coefficients are preferred over equally complex nonconstant ones.

All helpers are model agnostic and are shared by chain, square and triangular
calculations.
"""
from __future__ import annotations

from itertools import combinations
import math
import numpy as np

from .size_law import raw_basis_vector

CORE_BASIS_LIBRARY = ('1', 'invL', 'logL_over_L', 'invL2')
EXTENDED_BASIS_LIBRARY = CORE_BASIS_LIBRARY + ('invLogL',)


def normalize_library(bases):
    """Canonicalize a candidate library, keeping constant first if available.

    The automatic selector always makes the constant model available for a fair
    simplicity comparison, but generated candidates are *not* required to
    contain it.
    """
    out=[]
    for b in bases:
        b=str(b).strip()
        if b and b not in out:
            out.append(b)
    if '1' not in out:
        out.insert(0,'1')
    else:
        out.remove('1'); out.insert(0,'1')
    return tuple(out)


def generate_global_basis_candidates(library=CORE_BASIS_LIBRARY, max_terms=None):
    """Generate every nonempty basis subset up to ``max_terms``.

    Unlike the historical implementation, the constant basis is *not*
    compulsory.  For the default four-function library this produces 15
    candidates, including pure ``invL``, pure ``logL_over_L`` and pure
    ``invL2`` laws.
    """
    lib=normalize_library(library)
    if max_terms is None:
        max_terms=len(lib)
    max_terms=max(1,min(int(max_terms),len(lib)))
    out=[]
    for nterm in range(1,max_terms+1):
        out.extend(tuple(c) for c in combinations(lib,nterm))
    return out


def full_constant_mask(param_names, bases):
    """Mask with only the constant coefficient active for every parameter."""
    bases=tuple(bases)
    if '1' not in bases:
        raise ValueError('constant start requires basis 1 in the library')
    m=np.zeros((len(param_names),len(bases)),dtype=bool)
    m[:,bases.index('1')]=True
    return m


def parameterwise_forward_moves(param_names, bases, current_mask):
    """Historical add-only neighborhood, retained for API compatibility."""
    bases=tuple(bases); mask=np.asarray(current_mask,dtype=bool)
    moves=[]
    for p,pname in enumerate(param_names):
        for k,b in enumerate(bases):
            if mask[p,k]:
                continue
            z=mask.copy(); z[p,k]=True
            moves.append((pname,b,z))
    return moves


def parameterwise_stepwise_moves(param_names, bases, current_mask):
    """All one-edit sparse-support neighbors of a parameter-wise law.

    The neighborhood contains additions, deletions, and replacements.  The
    replacement move is essential: from a one-term constant law it can propose
    a pure ``1/L`` or pure ``log(L)/L`` law in one fair step rather than forcing
    every candidate to retain a hidden constant term.

    Every parameter keeps at least one active basis function.
    Returns ``(move_name, move_metadata, new_mask)`` tuples.
    """
    bases=tuple(bases); mask=np.asarray(current_mask,dtype=bool)
    if mask.shape != (len(param_names),len(bases)):
        raise ValueError('current mask shape mismatch')
    if np.any(mask.sum(axis=1)==0):
        raise ValueError('each parameter must have at least one active basis')
    moves=[]; seen=set()

    def add_move(name,meta,z):
        key=z.tobytes()
        if key==mask.tobytes() or key in seen:
            return
        seen.add(key); moves.append((name,meta,z))

    for p,pname in enumerate(param_names):
        active=list(np.flatnonzero(mask[p])); inactive=list(np.flatnonzero(~mask[p]))
        # Add one basis.
        for k in inactive:
            z=mask.copy(); z[p,k]=True
            add_move(f'add__{pname}__{bases[k]}',('add',pname,bases[k]),z)
        # Replace one active basis by one inactive basis.  This makes pure
        # decaying laws reachable directly from the constant start.
        for old in active:
            for new in inactive:
                z=mask.copy(); z[p,old]=False; z[p,new]=True
                add_move(
                    f'swap__{pname}__{bases[old]}__to__{bases[new]}',
                    ('swap',pname,bases[old],bases[new]),z
                )
        # Drop one term only if another remains for this parameter.
        if len(active)>1:
            for old in active:
                z=mask.copy(); z[p,old]=False
                add_move(f'drop__{pname}__{bases[old]}',('drop',pname,bases[old]),z)
    return moves


def _basis_design(bases,sizes,n_sites_fn=None):
    return np.stack([
        raw_basis_vector(bases,int(L),n_sites_fn(int(L)) if n_sites_fn is not None else None)
        for L in sizes
    ],axis=0)


def raw_coeff_for_bases(
    param_names,bases,init_params,source=None,train_sizes=None,n_sites_fn=None,mask=None
):
    """Initialize a candidate law by least-squares projection on training sizes.

    If ``source`` is absent, the projection target is the physical blind
    initialization ``x_p(L)=init_params[p]``.  If ``source`` is present, the
    target is that previous raw-basis law evaluated on the training sizes.

    This definition is important for pure decaying candidates: a pure ``1/L``
    law cannot have a constant raw coefficient, so its coefficient is chosen to
    approximate the same starting physical parameter values over the training
    window rather than being arbitrarily set to zero.

    ``mask`` defines the allowed raw support of each parameter.  Coefficients
    outside the support are exactly zero.
    """
    params=tuple(param_names); bases=tuple(bases)
    init=np.asarray(init_params,float)
    if init.shape != (len(params),):
        raise ValueError(f'init_params shape must be {(len(params),)}, got {init.shape}')
    if mask is None:
        mask=np.ones((len(params),len(bases)),dtype=bool)
    else:
        mask=np.asarray(mask,dtype=bool)
        if mask.shape != (len(params),len(bases)):
            raise ValueError(f'mask shape must be {(len(params),len(bases))}, got {mask.shape}')
    if np.any(mask.sum(axis=1)==0):
        raise ValueError('each parameter candidate needs at least one active basis')

    # Legacy/simple path when no projection grid is supplied.
    if train_sizes is None:
        if '1' not in bases or np.any(~mask[:,bases.index('1')]):
            raise ValueError('train_sizes are required to initialize candidates without active constant terms')
        C=np.zeros((len(params),len(bases)),float)
        C[:,bases.index('1')]=init
        if source is not None:
            src_b=tuple(source['bases']); src_C=np.asarray(source['best_coeff'],float)
            for k,b in enumerate(bases):
                if b in src_b:
                    C[:,k]=src_C[:,src_b.index(b)]
        C[~mask]=0.0
        return C

    sizes=tuple(int(L) for L in train_sizes)
    if len(sizes)==0:
        raise ValueError('train_sizes must be nonempty')
    B=_basis_design(bases,sizes,n_sites_fn)
    if source is None:
        Y=np.tile(init[None,:],(len(sizes),1))
    else:
        src_b=tuple(source['bases']); src_C=np.asarray(source['best_coeff'],float)
        if src_C.shape[0] != len(params):
            raise ValueError('source coefficient parameter dimension mismatch')
        Bs=_basis_design(src_b,sizes,n_sites_fn)
        Y=Bs@src_C.T

    C=np.zeros((len(params),len(bases)),float)
    for p in range(len(params)):
        idx=np.flatnonzero(mask[p])
        coef,_,_,_=np.linalg.lstsq(B[:,idx],Y[:,p],rcond=None)
        C[p,idx]=coef
    return C


def candidate_id(bases, mask=None):
    """Stable filesystem-friendly identifier for a model candidate."""
    bases=tuple(bases)
    if mask is None:
        return 'basis__'+'__'.join(bases)
    mask=np.asarray(mask,dtype=bool)
    if mask.shape[1] != len(bases):
        raise ValueError('mask/basis dimension mismatch')
    bits=[]
    for p in range(mask.shape[0]):
        active=[bases[k] for k in range(mask.shape[1]) if mask[p,k]]
        bits.append(f'p{p}-'+'.'.join(active))
    return 'mask__'+'__'.join(bits)


def selection_record(name, best, rows, mean, sem, mask=None):
    """Normalize optimizer/validation output into a selection record."""
    bases=list(best['bases'])
    if mask is None:
        m=np.ones((len(best['best_coeff']),len(bases)),dtype=bool)
    else:
        m=np.asarray(mask,dtype=bool)
    const_idx=bases.index('1') if '1' in bases else None
    n_nonconst=int(m.sum() - (int(m[:,const_idx].sum()) if const_idx is not None else 0))
    n_without_const=(
        int(np.sum(~m[:,const_idx])) if const_idx is not None else int(m.shape[0])
    )
    return {
        'name':name,'bases':bases,'n_basis':len(bases),
        'n_trainable_coefficients':int(best['n_trainable_coefficients']),
        'n_nonconstant_trainable_coefficients':n_nonconst,
        'n_parameters_without_constant':n_without_const,
        'train_mask':best.get('train_mask') if mask is None else m.astype(int).tolist(),
        'best_train_mean_E_per_site':float(best['best_mean_E_per_site']),
        'validation_mean_E_per_site':float(mean),'validation_sem':float(sem),
        'best_iter':int(best['best_iter']),'best_coeff':best['best_coeff'],
        'basis_transform':best['basis_transform'],'validation_rows':rows,
    }


def mean_energy_and_sem(rows):
    """Equal-size mean validation energy and propagated independent SEM."""
    if not rows:
        raise ValueError('validation rows must be nonempty')
    vals=np.asarray([float(r['E_per_site']) for r in rows],float)
    sems=np.asarray([float(r.get('E_per_site_sem',float('nan'))) for r in rows],float)
    mean=float(np.mean(vals))
    if np.all(np.isfinite(sems)):
        sem=float(np.sqrt(np.sum(sems*sems))/len(sems))
    else:
        sem=float('nan')
    return mean,sem


def complexity_key(record):
    """Lexicographic simplicity key after statistical screening.

    Fewer trainable coefficients wins first.  At equal dimension, fewer
    nonconstant coefficients wins, making the constant model the preferred
    one-term law when validation cannot distinguish it from a pure decaying
    one.  This is a tie-break only; a significantly better pure law still wins.
    """
    return (
        int(record.get('n_trainable_coefficients',10**9)),
        int(record.get('n_nonconstant_trainable_coefficients',10**9)),
        int(record.get('n_parameters_without_constant',10**9)),
        int(record.get('n_basis',10**9)),
        tuple(record.get('bases',())),
        str(record.get('name','')),
    )


def within_selection_band(record, best, sigma=1.0):
    """Whether ``record`` is statistically indistinguishable from ``best``."""
    dm=float(record['validation_mean_E_per_site'])-float(best['validation_mean_E_per_site'])
    sr=float(record.get('validation_sem',float('nan')))
    sb=float(best.get('validation_sem',float('nan')))
    if np.isfinite(sr) and np.isfinite(sb):
        tol=float(sigma)*math.sqrt(sr*sr+sb*sb)
    else:
        tol=1e-12
    return dm <= tol


def choose_simplest_within_error(records, sigma=1.0):
    """Choose the simplest candidate statistically tied with best validation energy."""
    if not records:
        raise ValueError('no model-selection records')
    finite=[r for r in records if np.isfinite(float(r['validation_mean_E_per_site']))]
    if not finite:
        raise ValueError('all validation energies are non-finite')
    best=min(finite,key=lambda r: float(r['validation_mean_E_per_site']))
    eligible=[r for r in finite if within_selection_band(r,best,sigma)]
    chosen=min(eligible,key=complexity_key)
    return chosen,best,eligible
