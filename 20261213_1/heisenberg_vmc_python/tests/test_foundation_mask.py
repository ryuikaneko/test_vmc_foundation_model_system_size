import json
import numpy as np

from common.foundation_sr import build_train_mask


def test_default_mask_preserves_legacy_all_coeff_training():
    params=['m_xy','delta3','gJ']
    bases=['1','invL2','logL_over_L','invL']
    mask=build_train_mask(params,bases)
    assert mask.shape == (3,4)
    assert np.all(mask)


def test_explicit_matrix_mask():
    params=['m_xy','delta3','gJ']
    bases=['1','invL2','logL_over_L','invL']
    raw=[[0,0,1,0],[1,0,0,0],[0,0,0,1]]
    mask=build_train_mask(params,bases,mask_json=json.dumps(raw))
    assert np.array_equal(mask,np.asarray(raw,dtype=bool))


def test_named_parameter_wise_basis_mask():
    params=['m_xy','delta3','gJ']
    bases=['1','invL2','logL_over_L','invL']
    spec={
        'm_xy':['logL_over_L'],
        'delta3':['1'],
        'gJ':['invL'],
    }
    mask=build_train_mask(params,bases,train_bases_json=json.dumps(spec))
    expected=np.array([[0,0,1,0],[1,0,0,0],[0,0,0,1]],dtype=bool)
    assert np.array_equal(mask,expected)


def test_omitted_parameter_is_frozen_in_named_mode():
    params=['m_xy','delta3','gJ']
    bases=['1','invL']
    spec={'m_xy':['1']}
    mask=build_train_mask(params,bases,train_bases_json=json.dumps(spec))
    assert np.array_equal(mask,np.array([[1,0],[0,0],[0,0]],dtype=bool))


def test_all_frozen_rejected():
    params=['m_xy','delta3','gJ']
    bases=['1']
    try:
        build_train_mask(params,bases,mask_json='[[0],[0],[0]]')
    except ValueError as exc:
        assert 'freezes every coefficient' in str(exc)
    else:
        raise AssertionError('expected ValueError')


if __name__=='__main__':
    test_default_mask_preserves_legacy_all_coeff_training()
    test_explicit_matrix_mask()
    test_named_parameter_wise_basis_mask()
    test_omitted_parameter_is_frozen_in_named_mode()
    test_all_frozen_rejected()
    print('PASS foundation_mask')
