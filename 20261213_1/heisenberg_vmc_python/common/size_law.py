"""Size-law bases and numerically stable coefficient coordinates.

The physical law is always expressed in the *raw* named basis, for example

    x_p(L) = c[p,0] + c[p,1]/L + c[p,2] log(L)/L.

SR may use an invertible linear reparameterization of those basis functions to
improve conditioning.  Reparameterization never changes the represented
function family.  For parameter-wise sparse laws, transforms can be fitted
inside each parameter's trainable support so that an inactive/frozen raw basis
coefficient is never reintroduced by a coordinate change.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

BASIS = {
    '1': lambda L: 1.0,
    'invL': lambda L: 1.0/L,
    'invL2': lambda L: 1.0/(L*L),
    'invN': lambda L,N=None: 1.0/(N if N is not None else L),
    'logL_over_L': lambda L: math.log(L)/L,
    # Extended robustness/fairness candidate.  It is intentionally not in the
    # default automatic-selection core library.
    'invLogL': lambda L: 1.0/math.log(L),
}


def raw_basis_vector(bases,L,N=None):
    vals=[]
    if 'invLogL' in bases and float(L) <= 1.0:
        raise ValueError('invLogL requires L>1')
    for b in bases:
        if b not in BASIS:
            raise ValueError(f'unknown basis {b}; available={tuple(BASIS)}')
        if b=='invN':
            vals.append(BASIS[b](float(L),N))
        else:
            vals.append(BASIS[b](float(L)))
    return np.asarray(vals,float)


@dataclass(frozen=True)
class BasisTransform:
    """Shared linear basis reparameterization ``z = matrix @ raw_basis``."""
    mode: str
    bases: tuple[str,...]
    matrix: np.ndarray
    labels: tuple[str,...]
    train_sizes: tuple[int,...]
    raw_train_matrix: np.ndarray
    transformed_train_matrix: np.ndarray

    def vector(self,L,N=None):
        return np.asarray(self.matrix,float) @ raw_basis_vector(self.bases,L,N)

    def parameter_matrix(self,nparam,L,N=None):
        z=self.vector(L,N)
        return np.tile(z,(int(nparam),1))

    def coeff_to_raw(self,C_internal):
        return np.asarray(C_internal,float) @ np.asarray(self.matrix,float)

    def coeff_from_raw(self,C_raw):
        return np.asarray(C_raw,float) @ np.linalg.inv(np.asarray(self.matrix,float))

    def coefficient_labels(self,param_names):
        return [f'{p}__{b}' for p in param_names for b in self.labels]

    def metadata(self):
        return {
            'type':'shared',
            'mode':self.mode,
            'bases':list(self.bases),
            'labels':list(self.labels),
            'train_sizes':list(self.train_sizes),
            'matrix':np.asarray(self.matrix,float).tolist(),
            'raw_train_matrix':np.asarray(self.raw_train_matrix,float).tolist(),
            'transformed_train_matrix':np.asarray(self.transformed_train_matrix,float).tolist(),
        }


@dataclass(frozen=True)
class ParameterBasisTransform:
    """Support-preserving per-parameter basis reparameterization.

    ``matrices[p]`` maps the common raw basis vector to the internal feature
    vector used for parameter ``p``.  The matrix is block diagonal with respect
    to trainable/frozen coordinates: active coordinates are orthogonalized only
    inside their own active raw support, while frozen coordinates remain
    identity coordinates.  Consequently, a parameter whose active support is
    pure ``invL`` cannot acquire a hidden constant term through preconditioning.
    """
    mode: str
    bases: tuple[str,...]
    param_names: tuple[str,...]
    train_mask: np.ndarray
    matrices: np.ndarray  # [n_param,n_basis,n_basis]
    labels_by_param: tuple[tuple[str,...],...]
    train_sizes: tuple[int,...]

    def parameter_matrix(self,nparam,L,N=None):
        if int(nparam) != len(self.param_names):
            raise ValueError('parameter dimension does not match fitted transform')
        b=raw_basis_vector(self.bases,L,N)
        return np.einsum('pij,j->pi',np.asarray(self.matrices,float),b)

    def coeff_to_raw(self,C_internal):
        C=np.asarray(C_internal,float)
        if C.shape != self.train_mask.shape:
            raise ValueError(f'coefficient shape must be {self.train_mask.shape}, got {C.shape}')
        return np.einsum('pi,pij->pj',C,np.asarray(self.matrices,float))

    def coeff_from_raw(self,C_raw):
        C=np.asarray(C_raw,float)
        if C.shape != self.train_mask.shape:
            raise ValueError(f'coefficient shape must be {self.train_mask.shape}, got {C.shape}')
        out=np.empty_like(C,float)
        for p,M in enumerate(np.asarray(self.matrices,float)):
            out[p]=C[p] @ np.linalg.inv(M)
        return out

    def coefficient_labels(self,param_names=None):
        names=self.param_names if param_names is None else tuple(param_names)
        if names != self.param_names:
            raise ValueError('parameter names do not match fitted transform')
        return [f'{p}__{lab}' for p,labs in zip(names,self.labels_by_param) for lab in labs]

    def metadata(self):
        return {
            'type':'parameter-wise',
            'mode':self.mode,
            'bases':list(self.bases),
            'param_names':list(self.param_names),
            'train_mask':np.asarray(self.train_mask,dtype=int).tolist(),
            'labels_by_param':[list(x) for x in self.labels_by_param],
            'train_sizes':list(self.train_sizes),
            'matrices':np.asarray(self.matrices,float).tolist(),
        }


def _raw_train_matrix(bases,sizes,n_sites_fn=None):
    return np.stack([
        raw_basis_vector(bases,L,n_sites_fn(L) if n_sites_fn is not None else None)
        for L in sizes
    ],axis=0)


def fit_basis_transform(bases,sizes,n_sites_fn=None,mode='none',eps=1e-12):
    """Fit an invertible transform on a single basis set.

    ``orthonormal`` always preserves the span.  If a constant basis is present
    and first, it is kept exactly equal to 1 and the remaining features are
    centered/orthogonalized against it.  If no constant is present, modified
    Gram--Schmidt is applied directly to the raw features (without centering),
    because subtracting a mean would introduce a constant outside the model
    family.

    ``center-normalize`` behaves similarly but does not orthogonalize different
    nonconstant features.  Without a constant in the model it performs RMS
    scaling only, again to preserve the represented family.
    """
    bases=tuple(bases); sizes=tuple(int(L) for L in sizes)
    if len(bases)==0:
        raise ValueError('basis set must be nonempty')
    if len(sizes)==0:
        raise ValueError('training sizes must be nonempty')
    mode=str(mode)
    if mode not in ('none','center-normalize','orthonormal'):
        raise ValueError(f'unknown basis transform mode {mode!r}')
    if '1' in bases and bases[0] != '1':
        raise ValueError('when present, constant basis "1" must be listed first')

    B=_raw_train_matrix(bases,sizes,n_sites_fn)
    nb=len(bases)
    if mode=='none':
        M=np.eye(nb); Z=B.copy(); labels=bases
        return BasisTransform(mode,bases,M,labels,sizes,B,Z)
    if len(sizes) < nb:
        raise ValueError(
            f'{mode} needs at least as many training sizes as basis functions; '
            f'got {len(sizes)} sizes for {nb} bases'
        )

    has_const=(bases[0]=='1')
    rows=[]; labels=[]
    start=0
    if has_const:
        rows.append(np.eye(nb)[0].copy()); labels.append('1'); start=1

    for j in range(start,nb):
        v=np.eye(nb)[j].copy()
        if has_const:
            # Center only when the constant basis is actually in the model.
            mu=float(np.mean(B@v))
            v=v-mu*rows[0]
        if mode=='orthonormal':
            # Orthogonalize against all previously constructed features.  For
            # no-constant models this starts from the first raw feature.
            for q in rows:
                fq=B@q; fv=B@v
                denom=float(np.mean(fq*fq))
                if denom <= eps:
                    raise ValueError('degenerate transformed basis')
                proj=float(np.mean(fv*fq))/denom
                v=v-proj*q
        f=B@v
        rms=float(np.sqrt(np.mean(f*f)))
        if not np.isfinite(rms) or rms <= eps:
            raise ValueError(
                f'basis {bases[j]!r} is linearly dependent/constant on training sizes {sizes}'
            )
        v=v/rms
        # Deterministic orientation.
        if float(np.dot(B@v,B[:,j])) < 0:
            v=-v
        rows.append(v)
        suffix='cn' if mode=='center-normalize' else 'orth'
        labels.append(f'{bases[j]}_{suffix}')

    M=np.stack(rows,axis=0)
    if np.linalg.matrix_rank(M) != nb:
        raise ValueError('fitted basis transform is singular')
    Z=B@M.T
    return BasisTransform(mode,bases,M,tuple(labels),sizes,B,Z)


def fit_parameter_basis_transform(
    bases,sizes,param_names,train_mask,n_sites_fn=None,mode='none',eps=1e-12
):
    """Fit support-preserving transforms independently for each parameter.

    Only trainable coordinates are mixed with one another.  Frozen coordinates
    remain identity directions.  This is the correct preconditioner for sparse
    parameter-wise model selection, where a mask encodes the allowed raw-basis
    support of each variational parameter.
    """
    bases=tuple(bases); sizes=tuple(int(L) for L in sizes); params=tuple(param_names)
    mask=np.asarray(train_mask,dtype=bool)
    if mask.shape != (len(params),len(bases)):
        raise ValueError(f'train mask shape must be {(len(params),len(bases))}, got {mask.shape}')
    matrices=[]; labels_by_param=[]
    for p,pname in enumerate(params):
        M=np.eye(len(bases),dtype=float)
        labels=list(bases)
        idx=np.flatnonzero(mask[p])
        if len(idx):
            active_bases=tuple(bases[k] for k in idx)
            tr=fit_basis_transform(active_bases,sizes,n_sites_fn,mode,eps)
            M[np.ix_(idx,idx)]=tr.matrix
            for local,k in enumerate(idx):
                labels[k]=tr.labels[local]
        matrices.append(M); labels_by_param.append(tuple(labels))
    return ParameterBasisTransform(
        mode,bases,params,mask.copy(),np.stack(matrices,axis=0),tuple(labels_by_param),sizes
    )


def basis_vector(bases,L,N=None,transform=None):
    """Evaluate named bases for the shared-transform API.

    For parameter-wise transforms use :func:`parameter_basis_matrix` instead.
    """
    if transform is None:
        return raw_basis_vector(bases,L,N)
    if isinstance(transform,ParameterBasisTransform):
        raise ValueError('parameter-wise transform requires parameter_basis_matrix()')
    if tuple(bases) != tuple(transform.bases):
        raise ValueError('basis names do not match fitted transform')
    return transform.vector(L,N)


def parameter_basis_matrix(bases,L,N,nparam,transform=None):
    """Return features ``B[p,k]`` used by each variational parameter."""
    if transform is None:
        b=raw_basis_vector(bases,L,N)
        return np.tile(b,(int(nparam),1))
    if tuple(bases) != tuple(transform.bases):
        raise ValueError('basis names do not match fitted transform')
    return transform.parameter_matrix(nparam,L,N)


@dataclass(frozen=True)
class DirectParameters:
    values_array: np.ndarray
    def values(self,L,N=None): return np.asarray(self.values_array,float)


@dataclass(frozen=True)
class AffineSizeLaw:
    """``coeff[p,k]`` times named basis ``k``."""
    coeff: np.ndarray
    bases: tuple[str,...]
    transform: BasisTransform|ParameterBasisTransform|None=None
    def values(self,L,N=None):
        C=np.asarray(self.coeff,float)
        B=parameter_basis_matrix(self.bases,L,N,C.shape[0],self.transform)
        return np.sum(C*B,axis=1)
    def raw_coeff(self):
        if self.transform is None:
            return np.asarray(self.coeff,float)
        return self.transform.coeff_to_raw(self.coeff)


def chain_default_law(coeff_const_delta3, coeff_delta3_invL2, coeff_m_logL_over_L, coeff_g_invL):
    # Parameter order [m_xy, delta3, gJ]
    C=np.array([[0,0,coeff_m_logL_over_L,0],
                [coeff_const_delta3,coeff_delta3_invL2,0,0],
                [0,0,0,coeff_g_invL]],float)
    return AffineSizeLaw(C,('1','invL2','logL_over_L','invL'))
