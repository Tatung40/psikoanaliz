import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT / 'validation/mirt_advanced/scope_matrix.json').read_text())['scopes']

def test_polytomous_bifactor_withheld_and_api_unsupported():
    mirt = pytest.importorskip('mirt')
    x = np.random.default_rng(0).integers(0, 3, (200, 9))
    with pytest.raises(Exception, match='dichotomous'):
        mirt.bfactor(x, [0, 0, 0, 1, 1, 1, 2, 2, 2], n_quadpts=5, max_iter=5, compute_standard_errors=False)
    assert MATRIX['PCM_bifactor']['level'] == 'WITHHELD' and MATRIX['PCM_bifactor']['decision'] == 'NO'
    for k in ('GRM_bifactor', 'GPCM_bifactor'):  # through the confirmatory orthogonal adapter, numerical scope only
        assert MATRIX[k]['level'] == 'EXPERIMENTAL' and MATRIX[k]['decision'] == 'PARTIAL'

def test_production_rejects_asymptote_families_and_unvalidated_exploratory():
    M = pytest.importorskip('core.irt_multidim')
    x = pd.DataFrame((np.random.default_rng(1).random((100, 6)) < .5).astype(int), columns=list('abcdef'))
    pat = [[1, 0]] * 3 + [[0, 1]] * 3
    for m in ('3PL', '4PL'):
        with pytest.raises(ValueError):
            M.fit(x, m, pat, max_iter=2)
    for m in ('PCM', 'Rasch', 'NRM'):
        with pytest.raises(ValueError):
            M.fit(x, m, pat, exploratory=True, max_iter=2)
    assert M.STATUS == 'EXPERIMENTAL / NOT CERTIFIED'

def test_no_scope_claims_certification_or_unavailable_r_backend():
    assert all('CERTIFIED' not in v.get('level', '') for v in MATRIX.values())
    assert MATRIX['R_backend']['available_to_users'] == 'NO'
    assert MATRIX['M4PL_mixed_asymptotes']['level'] == 'WITHHELD'
    # Existing complete-data 2D between-item numerical evidence is experimental,
    # not an inferential or missing-data certificate. Historical failures remain.
    for key,filename,stage in (
        ('M3PL_free_asymptote','expansion_evidence.json','B_free_c'),
        ('M4PL_free_asymptotes','free4_precision_evidence.json','C_free_2D_precision')):
        assert MATRIX[key]['level'] == 'EXPERIMENTAL'
        evidence=json.loads((ROOT/'validation/mirt_phase3'/filename).read_text())
        registered=next(s for s in evidence['stages'] if s['name']==stage)
        cases=[c for c in registered['cases'] if c['settings']['q']==2]
        assert cases and all(c['status']=='NUMERICALLY VALIDATED / NOT CERTIFIED' for c in cases)
        assert all(c['settings']['free_c'] and not c['settings']['within'] for c in cases)
        assert 'Complete' in MATRIX[key]['limits']

def test_stage1_criteria_unchanged():
    text = (ROOT / 'validation/mirt_stage1/criteria.json').read_bytes()
    assert hashlib.sha256(text).hexdigest() == CRITERIA_SHA

CRITERIA_SHA = '5b666c899ee9cc53e3683b99fe6d192816fdcc0731ca0a32b61607f612910d44'
