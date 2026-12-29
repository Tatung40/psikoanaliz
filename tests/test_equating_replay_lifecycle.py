"""Actual offline equating replay and cached mode restoration; no IRT calibration."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import pytest
from core.reproducible import begin,finish,public_call
from ui.reproducible_capture import replay_manifest,python_code,bundle
import ui.equating_view as view

ROOT=Path(__file__).resolve().parents[1]

def replay(rec,tmp_path,tail,*,timeout=60,diagnostic=False):
    manifest=replay_manifest(rec)
    assert not manifest["unsupported"],manifest["unsupported"]
    code=python_code(manifest)
    assert code is not None
    with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as archive:archive.extractall(tmp_path)
    if diagnostic:
        code="import faulthandler\nfaulthandler.enable()\nfaulthandler.dump_traceback_later(50, repeat=False)\n"+code+"\nfaulthandler.cancel_dump_traceback_later()\n"
    script=tmp_path/"analysis.py";script.write_text(code+"\n"+tail,encoding="utf-8")
    import time
    def children_cpu():
        if os.name == 'nt':
            return None  # Unix-only child CPU counter, diagnostic only
        import resource
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime+usage.ru_stime
    started=time.monotonic();cpu=children_cpu()
    try:
        run=subprocess.run([sys.executable,str(script)],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if diagnostic:
            used=children_cpu()
            print("REPLAY_TIMEOUT_DIAGNOSTIC="+json.dumps(dict(wall=time.monotonic()-started,child_CPU=None if cpu is None else used-cpu,timeout=timeout)),flush=True)
            print((exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr,bytes) else exc.stderr,flush=True)
        raise
    assert run.returncode==0,run.stderr
    return manifest

def test_real_item_constructor_and_transform_replay(tmp_path):
    rec=begin("equating")
    try:
        original=view._item("drm",[1.2,-.3,.15],"Madde-A")
        transformed=view._to_base(original,1.1,.2)
    finally:finish()
    assert [c["function"]for c in rec.calls]==["Item","Item.to_base"]
    encoded=dict(rec.calls[1]["arguments"]["values"])
    assert encoded["self"]=={"@":"ref","path":[0]}
    replay(rec,tmp_path,'import json\njson.dump(results[-1].p.tolist(),open("actual.json","w"))\n')
    np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),transformed.p,rtol=0,atol=1e-14)

@pytest.mark.parametrize("restore",["network","simultaneous"])
def test_cached_network_simultaneous_restores_real_producers(restore,tmp_path,monkeypatch):
    monkeypatch.setattr(view.st,"session_state",{})
    df=pd.read_csv(ROOT/"validation/equating/fixtures/irt_multi.csv").assign(c=0.)
    names=sorted(df.form.astype(str).unique());family="İki kategorili 2PL"
    def compute(kind):
        if kind=="network":return view.network_compute(df,family,"mean/mean",names[0],names[-1],names[1])
        return view.simultaneous_compute(df,family,"mean-mean",names[-1])
    previous=None;entries={}
    for kind in ("network","simultaneous"):
        rec=begin("equating",previous=previous)
        try:entries[kind]=view._cached(kind,kind,lambda:compute(kind))
        finally:finish()
        previous=rec
        assert not rec.errors
    rec=begin("equating",previous=previous)
    try:
        restored=view._cached(restore,restore,lambda:pytest.fail("Cached navigation must not recompute"))
    finally:finish()
    assert restored is entries[restore]
    assert rec.calls and not rec.errors
    target="network_compute"if restore=="network"else"simultaneous_compute"
    indices=[i for i,c in enumerate(rec.calls)if c["module"]=="ui.equating_view"and c["function"]==target]
    assert len(indices)==1
    index=indices[0]
    tail='r=results['+str(index)+']\n'
    tail+='import json\njson.dump({key:frame.to_json(orient="split",double_precision=15)for key,frame in r["tables"].items()},open("actual.json","w"))\n'
    replay(rec,tmp_path,tail)
    actual=json.loads((tmp_path/"actual.json").read_text())
    for key,expected in restored["result"]["tables"].items():
        pd.testing.assert_frame_equal(pd.read_json(io.StringIO(actual[key]),orient="split"),expected,check_dtype=False,check_exact=False,rtol=0,atol=1e-12)

def test_cached_unsupported_recording_remains_unsupported(monkeypatch):
    from core.equating_irt import Item
    monkeypatch.setattr(view.st,"session_state",{})
    rec=begin("equating")
    try:
        def unrecordable():
            return public_call("core.equating_irt","tcc",[Item("drm",np.array([1.,0.,0.]),"raw")],np.array([-1.,0.,1.]))
        view._cached("raw","same",unrecordable)
    finally:finish()
    assert rec.errors and rec.manifest()["status"]=="UNSUPPORTED"
    next_rec=begin("equating",previous=None)
    try:view._cached("raw","same",lambda:pytest.fail("No recomputation"))
    finally:finish()
    assert next_rec.errors and next_rec.manifest()["status"]=="UNSUPPORTED"
