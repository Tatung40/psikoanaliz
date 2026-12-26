"""Exercise the shipped generated replay in a fresh working directory."""
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from core import reproducible as api
from validation.irt_recovery import cases,natural


def run(model,online=False):
    opt = model=="3PL"
    x = (natural.CASES["3pl_1000x10_4"] if opt else cases.CASES["grm_masked_120x5x3_blank"])[-1]()
    labels = [f"I{i}" for i in range(x.shape[1])]
    recorder = api.begin("IRT "+model)
    module = "core.irt_masked_univariate"
    try:
        out = api.public_call(module,"fit_partial",x,model=model,items=labels,n_categories=None if opt else 3,
                              natural=opt,max_iter=500,tol=1e-4,n_quadpts=61)
        assert bool(out.masked_profile.get("natural"))==opt
        assert bool(out.masked_profile.get("boundary"))==opt
        scores = api.public_call(module,"observed_EAP",out,x)
        curve = api.public_call(module,"curvature",out,x,labels)
    finally:
        api.finish()
    manifest = recorder.manifest()
    code = api.python_code(manifest)
    assert code and len(manifest["calls"])==3, manifest["unsupported"]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"analysis.py"
        if not online:
            with zipfile.ZipFile(BytesIO(api.bundle(manifest,code))) as z:
                z.extractall(folder)
            assert path.read_text(encoding="utf8")==code
        # Assertions only. No scientific calculation added to generated code.
        path.write_text(code+f"""
assert results[0].numeric_binding.hex()=={out.numeric_binding.hex()!r}
assert results[0].solver_settings=={out.solver_settings!r}
assert results[1].to_json(double_precision=15)=={scores.to_json(double_precision=15)!r}
assert list(results[2]["tables"])=={list(curve["tables"])!r}
for k,v in {dict((k,v.to_json(double_precision=15)) for k,v in curve["tables"].items())!r}.items():
    assert results[2]["tables"][k].to_json(double_precision=15)==v
""",encoding="utf8")
        result = subprocess.run([sys.executable,"-X","utf8",str(path)],cwd=folder,timeout=240,
                                capture_output=True,env=dict(os.environ,PYTHONPATH=""))
        assert result.returncode==0,result.stderr.decode("utf8",errors="replace")[-1300:]
    print(model,manifest["source_commit"],"online" if online else "offline",out.solver_settings["solver"])


if __name__=="__main__":
    for m in ("GRM","3PL"):
        run(m,online="--online" in sys.argv)
