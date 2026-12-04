"""Batch5 scoped references plus actual first-click numerical replay. No R/MC."""
import hashlib,io,json,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/"validation/global_output_batch5"
def proof():return json.loads((BASE/"EVIDENCE.json").read_text())
def test_pinned_prior_defect_and_independent_derivatives():
 p=proof()["prior"];assert p["passed"]and p["upstream_defect_confirmed"]
 assert p["raw"]["version"]=="1.48"and p["upstream_max_error"]>1e-3
 for r in p["raw"]["rows"]:
  assert abs(r["correct_Hessian"]-r["numeric_Hessian"])<=1e-6+1e-7*abs(r["numeric_Hessian"])
  assert abs(r["upstream_gradient"]-r["numeric_gradient"])<=1e-6+1e-7*abs(r["numeric_gradient"])
 assert abs(p["raw"]["normal_numeric"]+.25)<=1e-6
def test_four_MAP_curvature_cells_keep_all_gates_and_negative_evidence():
 p=proof();assert p["new_item_calibrations"]==p["Monte_Carlo"]==0
 assert p["protocol_commit"]=="c9ff78b1de7f896da631ccb2d34d9fda3859a291"
 old=json.loads((ROOT/"validation/global_output_batch4/EVIDENCE.json").read_text())
 for name,r in p["binary"].items():
  assert r["passed"]and all(r["gates"].values())
  assert r["R"]["center_drift"]<=1e-12 and r["R"]["Jacobian_gap"]<=1e-8
  assert r["R"]["score_per_person"]<=1e-5 and r["R"]["condition"]<=1e8
  assert r["standardized_covariance_max"]<=.001
  assert not old["models"][name]["passed"]  # original Oakes failure is not rewritten
@pytest.mark.parametrize("name",["1PL_common","2PL"])
def test_archived_full_covariance_feeds_only_curvature_SD(name):
 from tests.test_global_output_batch4 import archived_MAP
 from core.irt_binary_map_curvature import curvature_table
 out=archived_MAP(name);items=out.fit.model.item_names
 table,note=curvature_table(out,items);assert table is not None
 np.testing.assert_allclose(table["Posterior eğrilik SS"],np.sqrt(np.diag(out.fit.vcov)),atol=1e-14,rtol=0)
 assert not any("GA"in c or c.startswith("p")for c in table)
 out.fit.latent_covariance=np.array([[1.1]]);assert curvature_table(out,items)[0]is None
 out.fit.latent_covariance=np.eye(1);out.solver_settings["n_quadpts"]=21
 assert curvature_table(out,items)[0]is None
def test_recovery_proof_in_offline_runtime_and_postprocess():
 from core.reproducible import _runtime_assets
 from core.academic_screen_results import primary
 call=dict(module="core.irt_binary_map_curvature",function="curvature_table")
 assert not primary(call)and BASE/"EVIDENCE.json"in _runtime_assets([call])
def test_inventory_cannot_promote_inference_or_change_denominator():
 from validation.global_output_batch5.inventory import build
 old=json.loads((ROOT/"validation/global_output_batch4/INVENTORY.json").read_text())
 now=build();key=lambda c:tuple(c[k]for k in("module","model","estimator","data_condition","output"))
 before={key(c):c for c in old["cells"]}
 assert len(now["cells"])==len({key(c)for c in now["cells"]})==699
 assert now["platform_exhaustive"]is False
 for c in now["cells"]:
  if before[key(c)]["after"]!="REQUIRES NUMERICAL VALIDATION":assert c["after"]==before[key(c)]["after"]
 assert now["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert now["counts_after"]["UNSUPPORTED RUNTIME"]==75
@pytest.mark.parametrize("model",["1PL","2PL"])
def test_actual_first_click_MAP_curvature_exports_replay_and_no_refit(model,tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 from tests.test_equating_replay_lifecycle import replay
 import core.irt_binary_item_map as target
 calls=[];real=target.fit_binary_item_map
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(model);return real(*a,**kw)
 monkeypatch.setattr(target,"fit_binary_item_map",observed)
 source=ROOT/"tests/fixtures/irt_b10"/("data_irt2pl_ok.csv"if model=="2PL"else"data_irt1pl_ok.csv")
 frame=pd.read_csv(source).astype(int);page=f"MTK: Python mirt {model}"
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
 state=dict(raw_df=frame,scored_df=frame,item_cols=list(frame),id_col=None,group_col=None,is_dichotomous=True,nav_page=page)
 state.update({f"python_mirt_estimation_{model}":"MAP",f"python_mirt_person_method_{model}":"WLE",f"python_mirt_solver_advanced_{model}":True,
  f"python_mirt_solver_{model}_max_iter":1000,f"python_mirt_solver_{model}_tol":1e-8,f"python_mirt_solver_{model}_n_quadpts":61})
 if model=="1PL":state["python_mirt_profile_1PL"]="Ortak a"
 for k,v in state.items():at.session_state[k]=v
 at.run();at.button(key=f"python_mirt_start_{model}").click().run()
 assert not at.exception,[e.value for e in at.exception]
 assert calls==[model]
 entry=at.session_state["python_mirt_bundle"][model];table=entry["inference"]
 assert table is not None and np.isfinite(table["Posterior eğrilik SS"]).all()
 assert not any("GA"in c for c in table)
 excel,archive=entry["files"];sheet=pd.read_excel(io.BytesIO(excel),sheet_name="Parametre_SH_GA")
 np.testing.assert_allclose(sheet["Posterior eğrilik SS"],table["Posterior eğrilik SS"],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(archive))as z:
  csv=pd.read_csv(z.open("tablolar/Parametre_SH_GA.csv"))
  np.testing.assert_allclose(csv["Posterior eğrilik SS"],table["Posterior eğrilik SS"],atol=1e-12,rtol=0)
 history=at.session_state["_academic_history"][page]
 word=history["legacy_docx"][0]if model=="2PL"else history["docx"];doc=Document(io.BytesIO(word))
 assert any("Posterior eğrilik SS"in[c.text for c in t.rows[0].cells]for t in doc.tables)
 assert {"python_mirt_2pl_academic_word"if model=="2PL"else"academic_word","repro_py","repro_zip"}<={b.key for b in at.get("download_button")}
 rec=at.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit_binary_item_map")==1
 idx=names.index("curvature_table")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+'][0]["Posterior eğrilik SS"].tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),table["Posterior eğrilik SS"],atol=1e-8,rtol=0)
 at.run();assert not at.exception and calls==[model]
 history=at.session_state["_academic_history"][page]
 assert(history["legacy_docx"][0]if model=="2PL"else history["docx"])is word
 at.radio(key=f"python_mirt_person_method_{model}").set_value("EAP").run()
 assert not at.exception and calls==[model]
 assert not at.session_state["_repro_pages"][page].errors

def archived_joint(name):
 from mirt.results.fit_result import FitResult
 a=json.loads((ROOT/"validation/mirt_cfa_phase1/EVIDENCE.json").read_text())["files"]
 f=json.loads(a[name+"/fixed_python/fit.json"]);v=pd.read_csv(io.StringIO(a[name+"/fit/raw_parameters.csv"]));meta=json.loads(a[name+"/fit/metadata.json"])
 x=pd.read_csv(io.StringIO(a[name+"/data.csv"]));cfg=json.loads(a[name+"/settings.json"]);pattern=np.asarray(cfg["pattern"],bool)
 f["parameters"]={"slopes":[[float(v.loc[(v.item==item)&(v.name==field),"value"].iloc[0])for field in("a1","a2")]for item in x],
                  "intercepts":[float(v.loc[(v.item==item)&(v.name=="d"),"value"].iloc[0])for item in x]}
 f.update(log_likelihood=meta["logLik"],converged=meta["converged"],latent_covariance=meta["covariance"])
 f["model"]["free_parameter_masks"]={"slopes":(pattern if name=="2PL"else np.zeros_like(pattern)).tolist(),"intercepts":[True]*15}
 fit=FitResult.from_dict(f)
 return dict(model=name,fit=fit,coded=x,pattern=pattern,covariance=np.array(meta["covariance"]),exploratory=False,correlated=True,
             settings={k:cfg[k]for k in("n_quadpts","max_iter","tol")},labels=("0","1"))
@pytest.mark.parametrize("name,case",[("Rasch","MIRT"),("2PL","MIRT_M2PL")])
def test_joint_information_at_actual_archived_center_and_refusals(name,case):
 from core.irt_mirt_joint_information import enrich
 if not proof().get(case,{}).get("passed"):pytest.skip("No passed independent joint reference for this family")
 out=archived_joint(name);original=out["fit"].model.parameters["intercepts"].copy()
 result=enrich(out,dict(metadata={},tables={}))
 assert "Joint_parameter_SD"in result["tables"]
 C=result["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float)
 R=np.asarray(proof()[case]["R"]["covariance"]);scale=np.sqrt(np.diag(R))
 assert np.max(abs(C-R)/(scale[:,None]*scale[None,:]))<=.001
 np.testing.assert_array_equal(original,out["fit"].model.parameters["intercepts"])
 cached=enrich(out,result);assert cached["tables"]["Joint_parameter_SD"]is result["tables"]["Joint_parameter_SD"]
 out["coded"]=out["coded"].iloc[:-1];assert not enrich(out,dict(metadata={},tables={}))["tables"]
def test_actual_first_click_joint_MIRT_exports_and_numerical_replay(tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from tests.test_equating_replay_lifecycle import replay
 import ui.irt_multidim_view as target
 calls=[];real=target.fit
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(kw);return real(*a,**kw)
 monkeypatch.setattr(target,"fit",observed)
 a=json.loads((ROOT/"validation/mirt_cfa_phase1/EVIDENCE.json").read_text())["files"];x=pd.read_csv(io.StringIO(a["Rasch/data.csv"]))
 # Real route, one cold item calibration. No cached R parameters enter the production initialization.
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
 for k,v in dict(raw_df=x,scored_df=None,item_cols=list(x),id_col=None,nav_page="Çok Boyutlu MTK (MIRT)",md_model="Rasch",md_dims=2,md_corr="Yalnız F1–F2",md_quad_2=15,md_iter=1000,md_tol=1e-7,md_pattern_15_2_False={"edited_rows":{7:{"F1":0,"F2":1}},"added_rows":[],"deleted_rows":[]}).items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 saved=app.session_state["mirt_multidim_result"];result=saved["result"]
 Path("validation-output/b5-software").mkdir(parents=True,exist_ok=True)
 Path("validation-output/b5-software/MRasch_cold.json").write_text(json.dumps(dict(metadata=result["metadata"],fit=saved["outcome"]["fit"].to_dict(include_standard_errors=False),settings=saved["outcome"]["settings"],masks={k:np.asarray(v).tolist()for k,v in saved["outcome"]["fit"].model.free_parameter_masks.items()}),default=str))
 assert len(calls)==1 and "Joint_parameter_SD"in result["tables"],result["metadata"]
 C=result["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float);assert np.linalg.eigvalsh(C).min()>0
 from reports.irt_multidim_report import downloads
 files=downloads(result)
 sheet=pd.read_excel(io.BytesIO(files["xlsx"]),sheet_name="Joint_parameter_SD")
 np.testing.assert_allclose(sheet["Ortak eğrilik SS"],result["tables"]["Joint_parameter_SD"]["Ortak eğrilik SS"],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(files["zip"]))as z:
  table=pd.read_csv(z.open("Joint_parameter_SD.csv"));np.testing.assert_allclose(table["Ortak eğrilik SS"],sheet["Ortak eğrilik SS"],atol=1e-12,rtol=0)
 from docx import Document
 word=app.session_state["_academic_history"]["Çok Boyutlu MTK (MIRT)"]["docx"]
 assert Document(io.BytesIO(word)).tables
 assert {"academic_word","repro_py","repro_zip"}<={b.key for b in app.get("download_button")}
 rec=app.session_state["_repro_pages"]["Çok Boyutlu MTK (MIRT)"];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit")==1
 idx=next(i for i in reversed(range(len(names)))if names[i]in("decorate_native","refresh_policy"))
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+']["tables"]["Joint_parameter_SD"]["Ortak eğrilik SS"].tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),result["tables"]["Joint_parameter_SD"]["Ortak eğrilik SS"],atol=1e-8,rtol=0)
 app.run();assert not app.exception and len(calls)==1
