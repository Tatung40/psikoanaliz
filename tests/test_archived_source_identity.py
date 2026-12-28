"""Protect all archived bytes; no generic historical/hash fallback."""
from pathlib import Path
import hashlib
from validation.archived_source_identity import LEGACY_SIZE,LEGACY_SHA,source_matches


def test_exact_legacy_prefix_and_only_reviewed_extension(tmp_path):
    data=Path('core/irt_dif.py').read_bytes()
    assert hashlib.sha256(data[:LEGACY_SIZE]).hexdigest()==LEGACY_SHA
    assert source_matches('core/irt_dif.py',LEGACY_SHA)
    core=tmp_path/'core';core.mkdir();path=core/'irt_dif.py'
    for bad in [data.replace(b'LR',b'XX',1),data+b'\nSCORE_TOLERANCE = 1\n',
                data+b'\ndef dif_analysis(): pass\n',data.replace(b'kinds=None',b'kinds=print(1)'),
                data+b'\ndef extra(): pass\n']:
        path.write_bytes(bad)
        assert not source_matches(path,LEGACY_SHA)
    path.write_bytes(data[:LEGACY_SIZE])
    assert source_matches(path,LEGACY_SHA)
    # An unrelated file or a different expected identity never receives this exception.
    other=tmp_path/'unrelated.py';other.write_bytes(data)
    assert not source_matches(other,LEGACY_SHA)
    assert not source_matches('core/irt_dif.py','0'*64)


def test_frozen_auditor_view_never_changes_data_or_other_source_hashes():
    from types import SimpleNamespace
    from validation.archived_source_identity import historical_digest
    module=SimpleNamespace(digest=lambda b:hashlib.sha256(b).hexdigest())
    original=module.digest;source=Path('core/irt_dif.py').read_bytes()
    payload=b'unchanged raw scientific record'
    with historical_digest(module):
        assert module.digest(source)==LEGACY_SHA
        assert module.digest(payload)==hashlib.sha256(payload).hexdigest()
        changed=source.replace(b'LR',b'XX',1)
        assert module.digest(changed)!=LEGACY_SHA
    assert module.digest is original
    assert module.digest(source)==hashlib.sha256(source).hexdigest()

def test_source_identity_stays_anchored_when_replay_imports_runtime_copy(tmp_path,monkeypatch):
    import importlib.util,sys,shutil
    from validation import archived_source_identity as audit
    from validation import source_reversal
    root=audit._ROOT
    replay=tmp_path/"runtime"/"validation";replay.mkdir(parents=True)
    for name in ("source_reversal.py","SOURCE_REVERSALS.json"):
        shutil.copyfile(root/"validation"/name,replay/name)
    spec=importlib.util.spec_from_file_location("validation.source_reversal",replay/"source_reversal.py")
    copied=importlib.util.module_from_spec(spec);spec.loader.exec_module(copied)
    monkeypatch.setitem(sys.modules,"validation.source_reversal",copied)
    path=root/"core/rasch.py"
    expected="405dd1720bdea1e811ad3c34eeec49af7f8f608fde143d7c71adebb8d0a38a17"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="14d5117e4d65b73db443a651de5f628d977c905012f79a2d9a25932f93e923b8"
    assert copied.amended_relative(path) is None  # wrong root in the original caller
    assert hashlib.sha256(copied.original_bytes(root,"core/rasch.py")).hexdigest()==expected
    assert source_matches(path,expected)
    assert not source_matches(path,"0"*64)
    outside=tmp_path/"core"/"rasch.py";outside.parent.mkdir()
    outside.write_bytes(path.read_bytes())
    assert not source_matches(outside,expected)
    # Undocumented edits must not disappear when exact reversal is applied.
    outside.write_bytes(path.read_bytes()+b"\n# unregistered edit\n")
    assert hashlib.sha256(copied.original_bytes(tmp_path,"core/rasch.py")).hexdigest()!=expected
    assert not source_matches(outside,expected)
