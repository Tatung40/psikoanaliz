"""Frozen Batch7 contracts; no fits, scoring or new references."""
import base64,hashlib,json,zlib
from pathlib import Path
import numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/global_output_batch7"
NAMES=("Rasch","2PL","PCM","GPCM","GRM")
def proof():return json.loads((HERE/"EVIDENCE.json").read_text())
def raw(name,file):
 p=json.loads((HERE/("RAW_"+name+".json")).read_text())["files"][file];b=zlib.decompress(base64.b64decode(p["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==p["sha256"];return b.decode()
@pytest.mark.parametrize("name",NAMES)
def test_actual_independent_joint_reference_gates_and_preserved_failures(name):
 r=proof()["models"][name]
 if not r["passed"]:
  assert r.get("error")or not all(r.get("gates",{}).values())
  if name=="Rasch":assert json.loads(raw(name,"R_STABILITY.json"))["stability"]>.001
  return
 assert all(r["gates"].values())and r["execution"]["total_seconds"]<=900
 R=json.loads(raw(name,"R_INFORMATION.json"));P=json.loads(raw(name,"Python.json"))
 assert R["full_coordinates"]==P["full_coordinates"]==({"2PL":33,"PCM":63,"GPCM":78,"GRM":78}[name])
 C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C));assert np.max(abs(C-D)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(s-np.sqrt(np.diag(D)))<=1e-5+.001*abs(s))
 assert max(R["score_per_person"],P["score_per_person"])<=1e-5 and max(R["condition"],P["condition"])<=1e8
 assert max(R["information_stability"],P["information_stability"])<=.001 and R["Jacobian_gap"]<=1e-8
 assert R["center_drift"]<=1e-12 and R["free_coordinate_center_gap"]<=1e-12
 assert json.loads(raw(name,"VERSIONS.json"))["mirt"]=="1.48"
 assert proof()["new_item_calibrations"]==proof()["Monte_Carlo"]==0
def test_exact_699_inventory_no_inferential_promotion():
 from validation.global_output_batch7.inventory import build
 old=json.loads((ROOT/"validation/global_output_batch6/INVENTORY.json").read_text());now=build()
 key=lambda c:tuple(c[k]for k in("module","model","estimator","data_condition","output"));previous={key(c):c for c in old["cells"]}
 assert len(now["cells"])==len({key(c)for c in now["cells"]})==699 and not now["platform_exhaustive"]
 assert now["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and now["counts_after"]["UNSUPPORTED RUNTIME"]==75
 for c in now["cells"]:
  if previous[key(c)]["after"]!="REQUIRES NUMERICAL VALIDATION":assert c["after"]==previous[key(c)]["after"]
def test_runtime_assets_and_postprocess():
 from core.reproducible import _runtime_assets
 from core.academic_screen_results import primary
 call=dict(module="core.irt_mirt_3d_information",function="enrich");assert not primary(call)
 for f in("EVIDENCE.json","PROTOCOL.json","joint_kernel.py"):assert HERE/f in _runtime_assets([call])
 assert ROOT/"validation/global_output_batch5/joint_kernel.py"in _runtime_assets([call])
