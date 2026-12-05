"""Frozen proof and default invariance only; no new R, calibration or scoring."""
import base64,hashlib,json,zlib
from pathlib import Path
import numpy as np,pytest
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/global_output_batch8"
def evidence():return json.loads((HERE/"EVIDENCE.json").read_text())
def raw(name,file):
 r=json.loads((HERE/("RAW_"+name+".json")).read_text())["files"][file];b=zlib.decompress(base64.b64decode(r["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==r["sha256"];return b.decode()
@pytest.mark.parametrize("name",("Rasch","2PL"))
def test_actual_fixed_point_original_gates(name):
 e=evidence();r=e["models"][name]
 if not r["passed"]:
  assert r.get("error")or not all(r.get("gates",{}).values());return
 assert all(r["gates"].values())and e["new_item_calibrations"]==e["Monte_Carlo"]==0
 R=json.loads(raw(name,"R_INFORMATION.json"));P=json.loads(raw(name,"Python.json"));C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C))
 assert C.shape==D.shape==((18,18)if name=="Rasch"else(33,33))
 assert np.max(abs(C-D)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(s-np.sqrt(np.diag(D)))<=1e-5+.001*abs(s))
 assert max(R["score_per_person"],P["score_per_person"])<=1e-5
 assert max(R["information_stability"],P["information_stability"])<=.001
 assert R["center_drift"]<=1e-12 and R["free_coordinate_center_gap"]<=1e-12 and R["Jacobian_gap"]<=1e-8
 if name=="2PL":
  d=json.loads(raw(name,"REFINEMENT.json"));assert d["applied"]and d["seconds"]<=10 and 1<=d["iterations"]<=3
  assert d["candidate_gradient_per_person"]<=1e-5 and d["candidate_logLik"]>=d["raw_logLik"]
  assert all(a["backtracking"]<8 for a in d["steps"])
def test_original_negative_evidence_and_default_preserved():
 from tests.test_global_output_batch7 import raw as old
 assert json.loads(old("Rasch","R_STABILITY.json"))["stability"]>.001
 cold=json.loads((ROOT/"validation/global_output_batch7/COLD_2PL_REFUSAL.json").read_text());assert cold["metadata"]["Joint_information_score_per_person"]>1e-5
 coldR=json.loads((HERE/"COLD_RASCH_REFUSAL.json").read_text());assert coldR["metadata"]["Joint_information_score_per_person"]>1e-5 and coldR["metadata"]["Joint_information_refusal"]=="Full joint stationarity/likelihood gate failed"
 r=evidence()["models"]["2PL"];assert not r["passed"]
 d=r["continuation"];assert not d["applied"]and d["termination"]=="BOUNDED_REFUSAL"
 assert d["iterations"]==1 and d["steps"][0]["logLik"]>=d["raw_logLik"]and "TimeoutError"in d["error"]
 a=json.loads(raw("2PL","RAW_EM_FIT.json"));b=json.loads(raw("2PL","CANDIDATE_FIT.json"))
 for key in("parameters","latent_covariance","log_likelihood","n_iterations","converged","n_parameters"):assert a[key]==b[key]
def test_inventory_and_runtime_are_explicit():
 from validation.global_output_batch8.inventory import build
 from core.reproducible import _runtime_assets
 d=build();assert d["total_cells"]==699 and not d["platform_exhaustive"]
 assert d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and d["counts_after"]["UNSUPPORTED RUNTIME"]==75
 assert d["global_avoidable_withholding_count"]is None
 for c in d["cells"]:
  if c["before"]!=c["after"]:assert(c["module"],c["model"],c["estimator"],c["data_condition"])==("MIRT","MRasch3D_CFA","ML","complete")and c["output"]in("item_SE_vector","full_item_covariance")
 if(HERE/"PRODUCTION_EVIDENCE.json").is_file():
  assert d["new_limited_cells"]==2 and d["counts_after"]["AVAILABLE WITH LIMITED EVIDENCE"]==81 and d["counts_after"]["REQUIRES NUMERICAL VALIDATION"]==97
 call=dict(module="core.irt_mirt_3d_information",function="enrich")
 for f in("EVIDENCE.json","PROTOCOL.json"):assert HERE/f in _runtime_assets([call])
