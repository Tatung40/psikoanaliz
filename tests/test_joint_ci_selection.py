"""CI selection contract only; no estimator or scientific fixture mutation."""
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    'tests/test_joint_generator_manifest.py',
    'tests/test_joint_inference_fail_closed.py',
    'tests/test_joint_nrm_reconciliation.py',
    'tests/test_joint_pilot_infrastructure.py',
    'tests/test_joint_recovery_integration.py',
}


def test_joint_inference_tests_selected_by_workflow_and_pr_suite():
    workflow = (ROOT / '.github/workflows/python-mirt-dif-joint-reference.yml').read_text(encoding='utf-8')
    triggers = workflow.split('  pull_request:',1)[1].split('permissions:',1)[0]
    for name in TARGETS | {'core/joint_dif_inference.py','core/python_mirt_dif_rsm.py','tests/pr_suite.txt'}:
        assert "- '"+name+"'" in triggers, name
    job = workflow.split('  archived-audit:',1)[1].split('  paired:',1)[0]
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
        checkout = job.split('uses: actions/checkout@v4',1)[1].split('uses: actions/setup-python@v5',1)[0]
        assert 'fetch-depth: 0' in checkout, name
