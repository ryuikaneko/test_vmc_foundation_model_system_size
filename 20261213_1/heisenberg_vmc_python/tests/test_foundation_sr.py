import numpy as np

from common.foundation_sr import build_train_mask, coefficient_names, foundation_sr_step, safe_cosine
from common.runner import load_model
from common.size_law import AffineSizeLaw, basis_vector


def test_basis_vector_is_shared_with_affine_size_law():
    bases=('1','invL','invL2','invN','logL_over_L')
    b=basis_vector(bases,8,64)
    C=np.arange(10,dtype=float).reshape(2,5)/10.0
    law=AffineSizeLaw(C,bases)
    assert np.allclose(law.values(8,64),C@b)
    assert np.isclose(b[3],1/64)


def test_coefficient_names_follow_row_major_order():
    assert coefficient_names(('a','b'),('1','invL')) == ['a__1','a__invL','b__1','b__invL']


def test_safe_cosine_handles_zero_vector():
    assert np.isclose(safe_cosine([1,0],[1,0]),1.0)
    assert np.isnan(safe_cosine([0,0],[1,0]))


def test_foundation_sr_step_common_path_all_models():
    # Tiny smoke test: verifies chain/square/triangular all use exactly the same
    # common foundation-SR routine and preserve coefficient shape/diagnostics.
    cases=[
        ('chain',[8],np.array([[0.16],[-0.23],[-0.08]],float)),
        ('square',[4],np.array([[1.03],[0.69],[-0.52]],float)),
        ('triangular',[2],np.array([[2.80],[-0.36],[0.20],[-2.50],[-0.12]],float)),
    ]
    for model,sizes,C in cases:
        mod=load_model(model)
        mask=build_train_mask(mod.PARAM_NAMES,('1',))
        C2,train,d=foundation_sr_step(
            model,sizes,C,('1',),mask,123,0.05,0.0,
            dict(nsamp=4,ntherm=4,skip=1,refresh=2,global_prob=0.2),2e-4,
        )
        assert C2.shape == C.shape
        assert np.array_equal(C2,C)  # eta=0 probe
        assert len(train)==1
        assert d['per_size'][0]['L']==sizes[0]
        assert d['active_indices'].shape[0] == C.size
        assert np.isfinite(d['sr_metric_condition'])


if __name__=='__main__':
    test_basis_vector_is_shared_with_affine_size_law()
    test_coefficient_names_follow_row_major_order()
    test_safe_cosine_handles_zero_vector()
    test_foundation_sr_step_common_path_all_models()
    print('PASS foundation_sr')


def test_center_normalize_preserves_raw_law_and_orthogonalizes_constant():
    from common.size_law import fit_basis_transform
    bases=('1','invL')
    sizes=(4,6,8)
    tr=fit_basis_transform(bases,sizes,lambda L:3*L*L,'center-normalize')
    Z=tr.transformed_train_matrix
    assert np.allclose(Z[:,0],1.0)
    assert abs(np.mean(Z[:,1])) < 1e-12
    assert np.isclose(np.sqrt(np.mean(Z[:,1]**2)),1.0)
    C_raw=np.array([[2.5,-0.2],[-0.3,0.1]])
    C_int=tr.coeff_from_raw(C_raw)
    assert np.allclose(tr.coeff_to_raw(C_int),C_raw)
    for L in (2,4,6,8,10):
        raw=C_raw@basis_vector(bases,L,3*L*L)
        transformed=C_int@basis_vector(bases,L,3*L*L,tr)
        assert np.allclose(raw,transformed)


def test_orthonormal_basis_on_training_sizes():
    from common.size_law import fit_basis_transform
    bases=('1','invL','invL2')
    sizes=(4,6,8,10)
    tr=fit_basis_transform(bases,sizes,lambda L:L*L,'orthonormal')
    Z=tr.transformed_train_matrix
    gram=(Z.T@Z)/len(sizes)
    assert np.allclose(gram,np.eye(3),atol=1e-10)


def test_physical_trust_radius_scales_shared_update():
    from common.foundation_sr import _trust_scale_for_physical_step
    C=np.zeros((2,1),float)
    d=np.array([[3.0],[4.0]])
    scale,unscaled=_trust_scale_for_physical_step(
        C,d,eta=1.0,bases=('1',),sizes=(4,8),n_sites_fn=lambda L:L,
        basis_transform=None,trust_radius=0.5,
    )
    assert np.isclose(unscaled,5.0)
    assert np.isclose(scale,0.1)


def test_adaptive_fd_reports_selected_step_and_trust_bound():
    mod=load_model('chain')
    C=np.array([[0.10],[-0.20],[-0.03]],float)
    mask=build_train_mask(mod.PARAM_NAMES,('1',))
    C2,train,d=foundation_sr_step(
        'chain',[8],C,('1',),mask,321,0.05,0.5,
        dict(nsamp=6,ntherm=6,skip=1,refresh=2,global_prob=0.2),2e-4,None,
        hrel_candidates=(2e-4,1e-4),adaptive_condition_max=1e30,
        adaptive_gradient_max=1e30,trust_radius=1e-4,
    )
    assert d['adaptive_fd'] is True
    assert np.isclose(d['selected_hrel'],2e-4)
    assert d['adaptive_fd_update_skipped'] is False
    assert d['max_physical_step'] <= 1.000001e-4
    assert len(d['adaptive_fd_attempts']) == 1
    assert C2.shape == C.shape
