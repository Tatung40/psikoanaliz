import importlib.util, pathlib, pytest
spec = importlib.util.spec_from_file_location('li', pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'license_inventory.py')
li = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(li)
except ImportError:  # license-expression is a CI/audit tool, not a runtime dependency
    pytest.skip('license-expression not installed', allow_module_level=True)


def test_strict_spdx_rejects_unknown_ids_and_free_text():
    assert li.strict('MIT') is not None and li.strict('Apache-2.0 OR BSD-2-Clause') is not None
    assert li.strict('MIT AND NotARealLicense') is None and li.strict('BSD License') is None
    assert li.strict('LicenseRef-Undeclared') is None and li.strict('LicenseRef-Matplotlib') is not None


def test_permissive_evaluation_or_and_with():
    p = lambda e: li.permissive(li.strict(e))
    assert p('MIT AND BSD-3-Clause') and p('GPL-3.0-or-later OR MIT') and p('Apache-2.0 WITH LLVM-exception')
    assert not p('MIT AND GPL-3.0-or-later') and not p('MPL-2.0') and not p('LGPL-2.1-or-later')
    assert not p('GPL-3.0-or-later WITH GCC-exception-3.1')


def test_recorded_is_not_approved():
    assert set(li.POLICY['approved']) == set() or all({'approver', 'date', 'reference', 'version'} <= set(v) for v in li.POLICY['approved'].values())
