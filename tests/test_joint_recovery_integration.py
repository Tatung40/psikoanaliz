"""No-fit checks of immutable V4/V5/V6 evidence and unchanged inference gates."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'validation/evidence'
P = ROOT / 'validation/python_mirt_dif_joint'


def test_transferred_blobs_and_frozen_source_hashes():
    manifest = json.loads((P / 'RECOVERY_INTEGRATION_MANIFEST.json').read_text())
    for name, pin in manifest['files'].items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin['sha256'], name
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == pin['git_blob'], name
    for version in (4, 5, 6):
        protocol = json.loads((P / f'RECOVERY_PROTOCOL_V{version}.json').read_text())
        for name, sha in (protocol.get('source_sha256') or protocol['frozen_inputs']).items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
        assert protocol['limits']['kkt_per_person'] == 1e-5
        assert protocol['limits']['condition_max'] == 1e8
        assert protocol['limits']['loglik_abs'] == protocol['limits']['lr_abs'] == .001
        assert protocol['limits']['latent_abs'] == .005
        assert protocol['limits']['curvature_stability_max'] == .001


@pytest.mark.parametrize('model', ['3PL', '4PL'])
def test_all_32_native_common_and_lr_gates(model):
    old = pd.read_csv(E / f'python_mirt_dif_joint_305/v3/{model}/v3_{model}_rows.csv')
    if model == '3PL':
        rows = pd.read_csv(E / 'recovery_v4/phaseA/A_3PL_rows_rebuilt.csv')
        lr = pd.read_csv(E / 'recovery_v4/phaseA/A_3PL_lr_rebuilt.csv')
        repaired = {56}
    else:
        repairs = json.loads((E / 'recovery_v6/recovery/rows.json').read_text())
        assert [r['row'] for r in repairs] == [80, 77, 93, 102]
        for record in repairs:
            assert record['row_pass'] and all(record['gates'].values())
            assert [s['start'] for s in record['starts']] == [f'S{i}' for i in range(6)]
            selected = next(s for s in record['starts'] if s['start'] == record['selected'])
            assert selected['start_feasible']
            assert selected['em_mapping'] <= 1e-5 and selected['r_eval_mapping'] <= 1e-5
        rows = pd.concat([old.loc[~old.row.isin([r['row'] for r in repairs])],
                          pd.DataFrame([r['eval'] for r in repairs])], ignore_index=True)
        lr = pd.read_csv(E / 'recovery_v6/recovery/lr_rebuilt.csv')
        repaired = {77, 80, 93, 102}
    assert len(rows) == 32 and rows.row.nunique() == 32
    assert rows.row_pass.all() and rows.feasible_r.all() and rows.r_converged.all()
    for key in ['kkt_native_python', 'kkt_native_r', 'kkt_common_python', 'kkt_common_r']:
        assert (rows[key] <= 1e-5).all(), key
    for suffix in ['r', 'common_r', 'common_python']:
        assert (rows['lambda_min_'+suffix] > 0).all()
        assert (rows['condition_'+suffix] <= 1e8).all()
    assert (rows.stability_r <= .001).all() and (rows.latent_abs <= .005).all()
    assert (rows.d_loglik <= .001).all()
    indexed = rows.set_index('row')
    for engine in ['r', 'python']:
        rebuilt = np.array([2*(indexed.loc[h1, 'exact_'+engine]-indexed.loc[h0, 'exact_'+engine]) for h1, h0 in zip(lr.H1, lr.H0)])
        assert np.allclose(rebuilt, lr['LR_'+engine], atol=1e-10, rtol=0)
    assert len(lr) == 24 and (lr.d_LR <= .001).all() and lr.boundary.all()
    keep = ~old.row.isin(repaired)
    pd.testing.assert_frame_equal(old.loc[keep].set_index('row'), indexed.loc[old.loc[keep, 'row'], old.columns.drop('row')], check_dtype=False, atol=1e-12, rtol=0)


def test_evaluate_fix_stays_validation_only_and_is_our_bug():
    from validation.python_mirt_dif_joint.v6 import strip_eval
    old = (P / 'v4_fit.R').read_text()
    corrected = (P / 'v6_fit.R').read_text()
    assert strip_eval(old) == strip_eval(corrected)
    assert 'max_value_diff' in corrected and 'GroupPars' in corrected
    assert 'OUR_BUG' in (E / 'recovery_v6/RECONCILIATION.md').read_text()
    for source in (ROOT/'core').glob('*.py'):
        assert 'v6_fit.R' not in source.read_text(encoding='utf-8')


def test_status_is_numerical_only_and_ci_selects_this_guard():
    from core.python_mirt_dif import JOINT_R_EQUIVALENCE, JOINT_STATUS
    assert all(JOINT_R_EQUIVALENCE[m] == 'PASS' for m in ['3PL', '4PL', 'RSM'])
    assert JOINT_R_EQUIVALENCE['NRM'].startswith('FAIL:')
    assert 'WITHHELD' in JOINT_STATUS
    name = 'tests/test_joint_recovery_integration.py'
    assert name in (ROOT/'tests/pr_suite.txt').read_text().splitlines()
    job = (ROOT/'.github/workflows/python-mirt-dif-joint-reference.yml').read_text().split('  archived-audit:', 1)[1].split('  paired:', 1)[0]
    assert name in next(line for line in job.splitlines() if 'run: python -m pytest' in line)
