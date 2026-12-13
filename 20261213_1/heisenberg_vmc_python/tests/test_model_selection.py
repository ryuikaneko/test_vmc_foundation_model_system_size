import math
import numpy as np

from common.model_selection import (
    CORE_BASIS_LIBRARY,
    EXTENDED_BASIS_LIBRARY,
    choose_simplest_within_error,
    full_constant_mask,
    generate_global_basis_candidates,
    parameterwise_forward_moves,
    parameterwise_stepwise_moves,
    raw_coeff_for_bases,
)
from common.size_law import (
    raw_basis_vector,
    fit_basis_transform,
    fit_parameter_basis_transform,
    AffineSizeLaw,
)


def test_candidate_library_all_nonempty_subsets():
    c=generate_global_basis_candidates(CORE_BASIS_LIBRARY)
    assert c[0] == ('1',)
    assert len(c) == 15  # 2^4 - 1, constant is optional
    assert ('invL',) in c
    assert ('logL_over_L',) in c
    assert ('invL2',) in c
    assert ('1','invL','logL_over_L','invL2') in c
    e=generate_global_basis_candidates(EXTENDED_BASIS_LIBRARY)
    assert len(e) == 31
    assert ('invLogL',) in e


def test_invlogl_basis_and_transform():
    v=raw_basis_vector(('1','invLogL'),4)
    assert np.allclose(v,[1,1/math.log(4)])
    tr=fit_basis_transform(('1','invLogL'),(4,6,8),mode='orthonormal')
    Z=tr.transformed_train_matrix
    assert abs(np.mean(Z[:,1])) < 1e-12
    assert abs(np.mean(Z[:,1]**2)-1) < 1e-12


def test_pure_nonconstant_orthonormal_transform_preserves_span():
    bases=('invL','logL_over_L')
    sizes=(8,12,16,20)
    tr=fit_basis_transform(bases,sizes,mode='orthonormal')
    gram=(tr.transformed_train_matrix.T@tr.transformed_train_matrix)/len(sizes)
    assert np.allclose(gram,np.eye(2),atol=1e-10)
    C_raw=np.array([[0.7,-0.2]])
    C_int=tr.coeff_from_raw(C_raw)
    assert np.allclose(tr.coeff_to_raw(C_int),C_raw)
    for L in (8,14,28):
        raw=C_raw@raw_basis_vector(bases,L)
        transformed=C_int@tr.vector(L)
        assert np.allclose(raw,transformed)


def test_constant_preferred_within_error_band_even_vs_pure_law():
    records=[
        dict(name='constant',bases=['1'],n_basis=1,n_trainable_coefficients=3,
             n_nonconstant_trainable_coefficients=0,n_parameters_without_constant=0,
             validation_mean_E_per_site=-0.5000,validation_sem=0.0010),
        dict(name='pure_invL',bases=['invL'],n_basis=1,n_trainable_coefficients=3,
             n_nonconstant_trainable_coefficients=3,n_parameters_without_constant=3,
             validation_mean_E_per_site=-0.5005,validation_sem=0.0010),
    ]
    chosen,best,eligible=choose_simplest_within_error(records,sigma=1.0)
    assert best['name']=='pure_invL'
    assert chosen['name']=='constant'
    assert len(eligible)==2


def test_pure_model_wins_when_improvement_is_clear():
    records=[
        dict(name='constant',bases=['1'],n_basis=1,n_trainable_coefficients=3,
             n_nonconstant_trainable_coefficients=0,n_parameters_without_constant=0,
             validation_mean_E_per_site=-0.5000,validation_sem=0.0001),
        dict(name='pure_invL',bases=['invL'],n_basis=1,n_trainable_coefficients=3,
             n_nonconstant_trainable_coefficients=3,n_parameters_without_constant=3,
             validation_mean_E_per_site=-0.5020,validation_sem=0.0001),
    ]
    chosen,best,_=choose_simplest_within_error(records,sigma=1.0)
    assert best['name']=='pure_invL'
    assert chosen['name']=='pure_invL'


def test_parameterwise_stepwise_can_swap_constant_to_pure_basis():
    params=('m','d','g'); bases=('1','invL','logL_over_L')
    mask=full_constant_mask(params,bases)
    moves=parameterwise_stepwise_moves(params,bases,mask)
    swap=[x for x in moves if x[1] == ('swap','m','1','invL')]
    assert len(swap)==1
    z=swap[0][2]
    assert np.array_equal(z[0],[False,True,False])
    assert np.array_equal(z[1],[True,False,False])
    # Historical add-only helper remains available.
    adds=parameterwise_forward_moves(params,bases,mask)
    assert len(adds)==6


def test_raw_coeff_projection_initializes_pure_law_from_physical_value():
    params=('a','b'); bases=('invL',); sizes=(8,12,16,20,24)
    init=np.array([0.01,-0.02])
    C=raw_coeff_for_bases(params,bases,init,train_sizes=sizes)
    assert C.shape==(2,1)
    vals=np.array([AffineSizeLaw(C,bases).values(L) for L in sizes])
    # Least-squares projection should be substantially closer to the requested
    # physical initialization than a zero coefficient would be.
    target=np.tile(init,(len(sizes),1))
    assert np.mean((vals-target)**2) < np.mean(target**2)


def test_source_projection_for_support_swap_is_continuous_on_training_grid():
    params=('a',); sizes=(8,12,16,20,24)
    source={'bases':['1','invL'],'best_coeff':[[0.05,-0.2]]}
    C=raw_coeff_for_bases(params,('logL_over_L',),[0.01],source=source,train_sizes=sizes)
    src=AffineSizeLaw(np.array(source['best_coeff']),tuple(source['bases']))
    dst=AffineSizeLaw(C,('logL_over_L',))
    y=np.array([src.values(L)[0] for L in sizes])
    z=np.array([dst.values(L)[0] for L in sizes])
    zero=np.zeros_like(y)
    assert np.mean((z-y)**2) < np.mean((zero-y)**2)


def test_parameter_transform_does_not_reintroduce_frozen_constant():
    params=('m','d')
    bases=('1','invL')
    # m is pure invL; d is pure constant.
    mask=np.array([[0,1],[1,0]],dtype=bool)
    tr=fit_parameter_basis_transform(bases,(8,12,16,20),params,mask,mode='orthonormal')
    # Active m coordinate must not mix into raw constant column.
    M=np.asarray(tr.matrices)
    assert abs(M[0,1,0]) < 1e-14
    # Active d constant must not mix into raw invL.
    assert abs(M[1,0,1]) < 1e-14
    C_raw=np.array([[0.0,0.7],[-0.3,0.0]])
    C_int=tr.coeff_from_raw(C_raw)
    assert np.allclose(tr.coeff_to_raw(C_int),C_raw)
    law_raw=AffineSizeLaw(C_raw,bases)
    law_int=AffineSizeLaw(C_int,bases,tr)
    for L in (8,14,28):
        assert np.allclose(law_raw.values(L),law_int.values(L))
