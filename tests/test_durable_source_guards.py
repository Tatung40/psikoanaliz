"""No-fit integrity checks: durable source identity and byte-exact, fail-closed reversal."""
import hashlib,json
from pathlib import Path
import pytest
from core.historical_source import ADAPTER_REVERSAL,original_bytes
ROOT=Path(__file__).resolve().parents[1]

def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()

def test_durable_adapter_matches_all_original_P3_pins():
    name="core/irt_python_mirt_adapter.py"
    baseline=(ROOT/"validation/performance/BASELINE_ADAPTER.py.txt").read_bytes()
    assert blob(baseline)=="c71a422a7768ddf91544669aad87af30f686baf8"
    assert original_bytes(ROOT,name)==baseline
    from validation.source_reversal import original_bytes as legacy
    assert legacy(ROOT,name)==baseline
    pairs=json.loads((ROOT/"validation/SOURCE_REVERSALS.json").read_text())
    assert list(ADAPTER_REVERSAL)==pairs[name][0]
    for family in ("p3_empirical","p3_4pl_closure","binary_global_fit"):
        proof=json.loads((ROOT/("validation/evidence/"+family+"/CERTIFICATION.json")).read_text())
        for path,expected in proof["scientific_source_blobs"].items():
            assert blob(original_bytes(ROOT,path))==expected,(family,path)

def test_reversal_never_discards_unregistered_edits(tmp_path):
    name="core/irt_python_mirt_adapter.py";path=tmp_path/name;path.parent.mkdir(parents=True)
    current=(ROOT/name).read_bytes()
    for changed in (current+b"\n# extra\n",current.replace(b"tol=1e-4",b"tol=1e-2",1)):
        assert changed!=current
        path.write_bytes(changed)
        assert blob(original_bytes(tmp_path,name))!="c71a422a7768ddf91544669aad87af30f686baf8"
    other=tmp_path/"unrelated.py";other.write_bytes(current)
    assert original_bytes(tmp_path,"unrelated.py")==current

def test_analogous_transitive_guard_census():
    # All consumers of the affected P3 source family; no generic hash exemption.
    for path,marker in (
        ("core/irt_sx2_scoped.py","from core.historical_source import original_bytes"),
        ("core/irt_4pl_itemfit.py","from core.historical_source import original_bytes"),
        ("validation/p3_empirical/frozen_audit.py","from core.historical_source import original_bytes"),
        ("core/irt_global_fit.py","from validation.source_reversal import original_bytes"),
        ("validation/binary_global_fit/audit.py","from validation.source_reversal import original_bytes"),
        ("validation/p3_4pl_closure/frozen.py","from validation.source_pins import matches"),
    ):
        assert marker in (ROOT/path).read_text(),path
    # Future scientific_source_blobs consumers must explicitly participate.
    unreviewed=[]
    known={Path(p).as_posix() for p in (
        "core/irt_sx2_scoped.py","core/irt_4pl_itemfit.py","validation/p3_empirical/frozen_audit.py",
        "core/irt_global_fit.py","validation/binary_global_fit/audit.py","validation/p3_4pl_closure/frozen.py")}
    import ast
    for directory in ("core","validation"):
        for p in (ROOT/directory).rglob("*.py"):
            s=p.read_text();rel=p.relative_to(ROOT).as_posix()
            if "scientific_source_blobs" not in s:continue
            for node in ast.walk(ast.parse(s)):
                if isinstance(node,ast.For) and "scientific_source_blobs" in ast.unparse(node.iter):
                    if "sha1(" in ast.unparse(node) and rel not in known:
                        unreviewed.append(rel)
    assert not unreviewed, "Unreviewed analogous frozen source consumer: "+str(sorted(set(unreviewed)))

def test_P3_replay_contains_its_actual_source_verifier():
    import io,zipfile
    from core.reproducible import bundle
    for module in ("core.irt_sx2_scoped","core.irt_4pl_itemfit"):
        with zipfile.ZipFile(io.BytesIO(bundle(dict(packages={},calls=[dict(module=module,function="reference_table")]),"# no fit")))as z:
            assert z.read("runtime/core/historical_source.py")==(ROOT/"core/historical_source.py").read_bytes()
