"""CI selection contract only; no estimator or scientific fixture mutation."""
from pathlib import Path
import json
import shlex

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    'tests/test_joint_generator_manifest.py',
    'tests/test_joint_inference_fail_closed.py',
    'tests/test_joint_nrm_reconciliation.py',
    'tests/test_joint_pilot_infrastructure.py',
    'tests/test_joint_recovery_integration.py',
    'tests/test_joint_boundary_pointwise.py',
    'tests/test_joint_boundary_archive.py',
    'tests/test_joint_boundary_public.py',
    'tests/test_joint_parity_manifest.py',
}


def test_joint_inference_tests_selected_by_workflow_and_pr_suite():
    workflow = (ROOT / '.github/workflows/python-mirt-dif-joint-reference.yml').read_text(encoding='utf-8')
    triggers = workflow.split('  pull_request:',1)[1].split('permissions:',1)[0]
    for name in TARGETS | {'core/joint_dif_inference.py','core/python_mirt_dif_rsm.py','core/joint_dif_boundary.py','tests/pr_suite.txt',
                           'validation/boundary_cone/**','validation/evidence/joint_dif_pointwise/**','docs/JOINT_DIF_POINTWISE_GUIDE.md'}:
        assert "- '"+name+"'" in triggers, name
    job = workflow.split('  archived-audit:',1)[1].split('  pointwise-arithmetic:',1)[0]
    commands = [line.split('run:',1)[1].strip() for line in job.splitlines() if 'run: python -m pytest ' in line]
    assert len(commands)==1
    command = shlex.split(commands[0])
    assert TARGETS <= set(command)
    suite = [line.strip() for line in (ROOT/'tests/pr_suite.txt').read_text(encoding='utf-8').splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    for name in TARGETS:
        assert suite.count(name)==1, name
    # The retained -k expression must not remove tests from any new module.
    expression = command[command.index('-k')+1]
    assert expression == 'not three_group and not unverified_models'
    for name in TARGETS:
        assert 'three_group' not in name and 'unverified_models' not in name
        for line in (ROOT/name).read_text(encoding='utf-8').splitlines():
            if line.startswith('def test_'):
                assert 'three_group' not in line and 'unverified_models' not in line


def test_both_standard_pr_shards_fetch_committed_generator_history():
    workflow = (ROOT/'.github/workflows/pytest.yml').read_text(encoding='utf-8')
    for name in ('pytest', 'pytest-pr-shard-b', 'full-suite-shards'):
        job = workflow.split('  '+name+':',1)[1]
        checkout = job.split('uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262',1)[1].split('uses: actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065',1)[0]
        assert 'fetch-depth: 0' in checkout, name

WINDOWS_WATCHDOGS = {
    'tests/test_joint_pilot_infrastructure.py::test_real_windows_job_stops_tiny_non_scientific_cpu_loop',
    'tests/test_joint_pilot_infrastructure.py::test_real_windows_job_accounts_and_kills_descendants',
}


def test_linux_watchdog_skips_require_native_windows_execution():
    workflow = (ROOT/'.github/workflows/python-mirt-dif-joint-reference.yml').read_text(encoding='utf-8')
    job = workflow.split('  windows-watchdog:',1)[1].split('  paired:',1)[0]
    assert 'runs-on: windows-2022' in job
    for nodeid in WINDOWS_WATCHDOGS:
        assert job.count(nodeid) == 1, nodeid

    policy = json.loads((ROOT/'scripts/ci_skip_policy.json').read_text(encoding='utf-8'))
    records = {row['nodeid']: row for row in policy['additional_skips']}
    assert WINDOWS_WATCHDOGS <= records.keys()
    for nodeid in WINDOWS_WATCHDOGS:
        row = records[nodeid]
        assert row['required_workflow'] == '.github/workflows/python-mirt-dif-joint-reference.yml'
        assert row['required_job'] == 'windows-watchdog'
        assert row['linux_skip_is_not_pass'] is True


def test_pointwise_reference_job_is_arithmetic_only_and_pinned():
    workflow = (ROOT/'.github/workflows/python-mirt-dif-joint-reference.yml').read_text(encoding='utf-8')
    job = workflow.split('  pointwise-arithmetic:',1)[1].split('  windows-watchdog:',1)[0]
    assert "r-version: '4.6.1'" in job and 'cran::mirt@1.48' in job
    assert 'validation.boundary_cone.archive_arithmetic' in job
    assert 'validation/boundary_cone/crosscheck.R' in job
    assert 'validation/boundary_cone/verify_crosscheck.py' in job
    assert 'full_refit' not in job and 'reference.R' not in job

