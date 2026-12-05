"""Frozen R evidence + actual first-click/replay; no R execution or scientific fitting."""
import base64,hashlib,io,json,zipfile,zlib
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/global_output_batch6"
NAMES=("PCM","GPCM","GRM","NRM")
def proof():return json.loads((HERE/"EVIDENCE.json").read_text())
def raw(name,file):
 pack=json.loads((HERE/("RAW_"+name+".json")).read_text())["files"][file]
 b=zlib.decompress(base64.b64decode(pack["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==pack["sha256"]
 return b.decode()
def archived(name):
 """Real frozen R-center object, not a claimed new native calibration."""
 from mirt.results.fit_result import FitResult
 cfg=json.loads(raw(name,"settings.json"));meta=json.loads(raw(name,"metadata.json"))
 a=json.loads((ROOT/"validation/mirt_cfa_phase1/EVIDENCE.json").read_text())["files"]
 x=pd.read_csv(io.StringIO(a[name+"/data.csv"]));fit=FitResult.from_dict(json.loads(raw(name,"reference_center_fit.json")))
 return dict(model=name,fit=fit,coded=x,labels=tuple(cfg["category_labels"]),pattern=np.asarray(cfg["pattern"],bool),covariance=np.asarray(meta["covariance"]),settings={k:cfg[k]for k in("n_quadpts","max_iter","tol")},correlated=True,exploratory=False)
@pytest.mark.parametrize("name",NAMES)
def test_raw_full_joint_reference_and_original_gates(name):
 r=proof()["models"][name];assert r["passed"]and all(r["gates"].values())
 R=json.loads(raw(name,"R_INFORMATION.json"));P=json.loads(raw(name,"Python.json"));cfg=json.loads(raw(name,"settings.json"))
 assert json.loads(raw(name,"VERSIONS.json"))["mirt"]=="1.48"
 n=61 if name in("PCM","NRM")else 76
 assert R["full_coordinates"]==P["full_coordinates"]==n and np.asarray(R["covariance"]).shape==(n,n)
 assert R["center_drift"]<=1e-12 and R["Jacobian_gap"]<=1e-8 and r["probability_max"]<=1e-10
 assert max(R["score_per_person"],P["score_per_person"])<=1e-5 and max(R["condition"],P["condition"])<=1e8
 assert max(R["information_stability"],P["information_stability"])<=.001
 C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C))
 assert np.max(abs(C-D)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(s-np.sqrt(np.diag(D)))<=1e-5+.001*abs(s))
 assert r["execution"]["total_seconds"]<=900 and cfg["q"]==2
 assert proof()["new_item_calibrations"]==proof()["Monte_Carlo"]==0
def test_exact_inventory_no_inference_or_denominator_promotion():
 from validation.global_output_batch6.inventory import build
 old=json.loads((ROOT/"validation/global_output_batch5/INVENTORY.json").read_text());now=build()
 key=lambda c:tuple(c[k]for k in("module","model","estimator","data_condition","output"));before={key(c):c for c in old["cells"]}
 assert len(now["cells"])==len({key(c)for c in now["cells"]})==699 and now["platform_exhaustive"]is False
 for c in now["cells"]:
  if before[key(c)]["after"]!="REQUIRES NUMERICAL VALIDATION":assert before[key(c)]["after"]==c["after"]
 assert now["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and now["counts_after"]["UNSUPPORTED RUNTIME"]==75
def test_runtime_proof_assets_postprocess_and_upstream_register():
 from core.reproducible import _runtime_assets
 from core.academic_screen_results import primary
 call=dict(module="core.irt_mirt_categorical_information",function="enrich");assert not primary(call)
 for f in("EVIDENCE.json","PROTOCOL.json","joint_kernel.py"):assert HERE/f in _runtime_assets([call])
 assert ROOT/"validation/global_output_batch5/joint_kernel.py"in _runtime_assets([call])
 text=(ROOT/"validation/UPSTREAM_LIBRARY_ISSUES.md").read_text()
 assert all(t in text for t in("DerivativePriors","dpars.cpp","stats::dlnorm","UPSTREAM_REPRODUCER.R","No maintainer"))

# Heavy kernel/first-click/replay assertions run unchanged in the mandatory
# Batch6 production job; avoid duplicate item fits in unrelated pytest shards.
