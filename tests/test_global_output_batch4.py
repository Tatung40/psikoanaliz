"""Batch4 archived references and real first-click outputs; no R or science refits."""
import base64,io,json,zipfile,zlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/"validation/global_output_batch4"
def proof():return json.loads((BASE/"EVIDENCE.json").read_text())
def test_prospective_partial_decision_preserves_failures():
 d=proof();assert d["protocol_commit"]=="23301e0b5801ce0d6700226d3125d3c1e8e7cd9e"
 assert d["new_item_calibrations"]==d["Monte_Carlo"]==0 and not d["passed"]
 assert d["models"]["1PL_fixed"]["passed"]
 assert not d["models"]["1PL_common"]["passed"]and not d["models"]["2PL"]["passed"]
 assert all(d["kernel"][k]["passed"]for k in("gaussian","logistic","uniform"))
 assert (BASE/"ATTEMPT1.json").is_file()and(BASE/"RICHARDSON_EVIDENCE.json").is_file()
@pytest.mark.parametrize("kernel",["gaussian","logistic","uniform"])
def test_actual_kequate_SEE(kernel):
 from core.equating_kernel_uncertainty import kernel_eg_see
 r=proof()["kernel"][kernel]["R"]
 got=kernel_eg_see(r["frequencyX"],r["frequencyY"],kernel=kernel)
 np.testing.assert_allclose(got,r["SEE"],atol=1e-6,rtol=1e-5)
@pytest.mark.parametrize("bad",[[0,0],[1.1,2],[1,-1],[1,float("nan")]])
def test_kernel_SEE_no_imputation_or_clipping(bad):
 from core.equating_kernel_uncertainty import kernel_eg_see
 with pytest.raises(ValueError):kernel_eg_see(bad,[2,3])
def nominal_inputs():
 from tests.test_global_output_batch3_covariance import archived_information_outcome,original
 case=next(c for c in original()["cases"]if c["model"]=="NRM")
 x=pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(case["data"]["zlib_base64"])))).to_numpy(float)
 raw=json.loads(zlib.decompress(base64.b64decode(case["R_raw"]["zlib_base64"])))
 return x,np.asarray(raw["eap"]),archived_information_outcome("NRM").fit.model
@pytest.mark.parametrize("condition",["complete","partial"])
def test_nominal_category_permutation_and_masked_statistic(condition):
 from core.irt_nominal_fit import nominal_g2
 x,theta,model=nominal_inputs()
 if condition=="partial":x[(np.arange(x.size).reshape(x.shape)+1)%17==0]=np.nan
 got,tables=nominal_g2(x,theta,model.probability)
 np.testing.assert_allclose(got,proof()["nominal"][condition]["Python_G2"],atol=1e-8,rtol=0)
 assert [sum(g["N"]for g in t)for t in tables]==np.isfinite(x).sum(0).tolist()
 perm=np.array([2,0,3,1]);y=x.copy();obs=np.isfinite(y);y[obs]=np.argsort(perm)[y[obs].astype(int)]
 other,_=nominal_g2(y,theta,lambda z:model.probability(z)[:,:,perm])
 np.testing.assert_allclose(other,got,atol=1e-8,rtol=0)
def archived_MAP(name):
 """Actual archived R center/native matrix, not a claimed new fitted calibration."""
 from validation.binary_methods.compare import native
 old=json.loads((ROOT/"validation/binary_methods/EVIDENCE.json").read_text())
 p=pd.read_csv(io.StringIO(old["item_map_files"][name+"/R_items.csv"]))
 model=native("1PL"if name=="1PL_fixed"else"2PL",p.assign(c=0.,d=1.));fields=["difficulty"]if name=="1PL_fixed"else["discrimination","difficulty"]
 coef=pd.DataFrame({"discrimination":p.a.to_numpy(),"difficulty":p.b.to_numpy()},index=model.item_names)
 labels=[f"{field}[{item}]"for field in fields for item in model.item_names]
 fit=SimpleNamespace(model=model,converged=old["item_map_report"]["cases"][name]["R"]["converged"],se_method="oakes",
   vcov=np.asarray(proof()["models"][name]["Python"]["covariance"]),vcov_labels=labels,coef=lambda:coef)
 return SimpleNamespace(model="2PL"if name=="2PL"else"1PL",fit=fit,estimation="MAP",n_persons=1200 if name=="2PL"else 1000,n_items=10,solver_settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61))
def test_MAP_curvature_uses_independently_verified_profile_evidence():
 from core.irt_binary_map_curvature import curvature_table
 for name in("1PL_fixed","1PL_common","2PL"):
  out=archived_MAP(name);tab,reason=curvature_table(out,out.fit.model.item_names)
  if name!="1PL_fixed":
   recovered=json.loads((ROOT/"validation/global_output_batch5/EVIDENCE.json").read_text())
   assert recovered["binary"][name]["passed"]and not proof()["models"][name]["passed"]
  assert tab is not None and not any("GA"in c for c in tab)
  np.testing.assert_allclose(tab["Posterior eğrilik SS"],np.sqrt(np.diag(out.fit.vcov)),rtol=0,atol=1e-14)
  out.solver_settings["n_quadpts"]=21;assert curvature_table(out,out.fit.model.item_names)[0]is None
def test_new_helpers_are_postprocess_and_evidence_replays():
 from core.academic_screen_results import primary
 from core.reproducible import _runtime_assets
 for module in("core.equating_kernel_uncertainty","core.irt_binary_map_curvature","core.irt_nominal_fit"):
  call=dict(module=module,function="derived")
  assert not primary(call)and BASE/"EVIDENCE.json"in _runtime_assets([call])
def test_actual_first_click_kernel_exports_and_numerical_replay(tmp_path):
 from streamlit.testing.v1 import AppTest
 from docx import Document
 from tests.test_equating_replay_lifecycle import replay
 import ui.equating_view as V
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=180);page="Test Eşitleme: KTK"
 at.session_state["nav_page"]=page;at.run()
 at.radio(key="eq_source_ctt").set_value("example").run()
 at.selectbox(key="eq_ctt_type_EG").set_value("kernel").run();at.button(key="eq_ctt_run").click().run()
 assert not at.exception,[x.value for x in at.exception]
 entry=at.session_state[V.KEY][page];tab=entry["result"]["tables"]["Puan dönüşüm tablosu"];column="SEE (kernel, analitik EG)"
 assert column in tab and np.isfinite(tab[column]).all()
 files=entry["bundle"];s=pd.read_excel(io.BytesIO(files["xlsx"]),sheet_name="Puan dönüşüm tablosu")
 np.testing.assert_allclose(s[column],tab[column],atol=1e-12,rtol=0)
 doc=Document(io.BytesIO(files["docx"]));assert any(column==c.text for t in doc.tables for r in t.rows for c in r.cells)
 with zipfile.ZipFile(io.BytesIO(files["zip"]))as z:assert z.read("sonuclar.csv")==files["csv"]
 rec=at.session_state["_repro_pages"][page];assert not rec.errors
 names=[c["function"]for c in rec.calls];idx=names.index("kernel_eg_see")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+'].tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[column],atol=1e-12,rtol=0)
 word=files["docx"];at.run();assert at.session_state[V.KEY][page]["bundle"]["docx"]is word
@pytest.mark.parametrize("name",["1PL","NRM"])
def test_actual_first_click_item_outputs_and_offline_replay(name,tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 from tests.test_equating_replay_lifecycle import replay
 import ui.irt_python_library_view as V
 calls=[]
 if name=="1PL":
  import core.irt_binary_item_map as target
  fit_function="fit_binary_item_map"
 else:target=V;fit_function="fit_python_mirt"
 real=getattr(target,fit_function)
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(name);return real(*a,**kw)
 monkeypatch.setattr(target,fit_function,observed)
 if name=="1PL":frame=pd.read_csv(ROOT/"tests/fixtures/irt_b10/data_irt1pl_ok.csv").astype(int)
 else:
  x,_,_=nominal_inputs();frame=pd.DataFrame(np.array(list("ABCD"))[x.astype(int)],columns=[f"M{i+1:02}"for i in range(8)])
 page=f"MTK: Python mirt {name}";at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
 state=dict(raw_df=frame,scored_df=frame if name=="1PL"else pd.DataFrame(0,index=frame.index,columns=frame.columns),
  item_cols=list(frame),id_col=None,group_col=None,is_dichotomous=name=="1PL",nav_page=page)
 state.update({f"python_mirt_solver_advanced_{name}":True,f"python_mirt_solver_{name}_max_iter":1000 if name=="1PL"else 5000,
  f"python_mirt_solver_{name}_tol":1e-8,f"python_mirt_solver_{name}_n_quadpts":61})
 if name=="1PL":state.update(python_mirt_estimation_1PL="MAP",python_mirt_profile_1PL="Sabit a = 1")
 for k,v in state.items():at.session_state[k]=v
 at.run();at.button(key=f"python_mirt_start_{name}").click().run()
 assert not at.exception,[x.value for x in at.exception]
 assert calls==[name]
 fit=at.session_state[f"python_mirt_fit_{name}"]["outcome"].fit;assert fit.converged
 rec=at.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count(fit_function)==1,names
 if name=="1PL":
  table=at.session_state["python_mirt_bundle"][name]["inference"];assert table is not None
  column="Posterior eğrilik SS";idx=names.index("curvature_table");expr=f'results[{idx}][0]["{column}"].tolist()'
  excel,zipbytes=at.session_state["python_mirt_bundle"][name]["files"]
  sheet=pd.read_excel(io.BytesIO(excel),sheet_name="Parametre_SH_GA")
  np.testing.assert_allclose(sheet[column],table[column],rtol=0,atol=1e-12)
  assert not any("GA"in c for c in table)
 else:
  idx=names.index("itemfit_table");table=next(d.value for d in at.dataframe if "Nominal G²"in d.value)
  column="Nominal G²";expr=f'results[{idx}]["{column}"].tolist()'
  assert not any(c.startswith("p")or"df"in c for c in table)
  from core.irt_nominal_fit import export_bundle
  excel,archive=export_bundle(table)
  np.testing.assert_allclose(pd.read_excel(io.BytesIO(excel))["Nominal G²"],table["Nominal G²"],atol=1e-12,rtol=0)
  with zipfile.ZipFile(io.BytesIO(archive))as z:assert "Nominal_G2.csv"in z.namelist()
 docx=at.session_state["_academic_history"][page]["docx"];doc=Document(io.BytesIO(docx))
 assert any(column in [c.text for c in t.rows[0].cells]for t in doc.tables)
 assert {"academic_word","repro_py","repro_zip"}<={b.key for b in at.get("download_button")}
 replay(rec,tmp_path,'import json\njson.dump('+expr+',open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),table[column],rtol=0,atol=1e-8)
 at.run();assert not at.exception and calls==[name]
 assert at.session_state["_academic_history"][page]["docx"]is docx

 if name=="1PL":
  at.radio(key="python_mirt_person_method_1PL").set_value("WLE").run()
  assert not at.exception and calls==[name]
  assert not at.session_state["_repro_pages"][page].errors
  assert at.session_state["_academic_history"][page]["docx"]is not docx

def test_inventory_no_inferential_or_runtime_scope_transfer():
 from validation.global_output_batch4.inventory import build
 original=json.loads((ROOT/"validation/global_output_batch3/INVENTORY.json").read_text())
 actual=build();key=lambda c:tuple(c[k]for k in("module","model","estimator","data_condition","output"))
 old={key(c):c for c in original["cells"]}
 assert len(actual["cells"])==len({key(c)for c in actual["cells"]})==699
 for c in actual["cells"]:
  if old[key(c)]["after"]!="REQUIRES NUMERICAL VALIDATION":assert c["after"]==old[key(c)]["after"],key(c)
 assert actual["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert actual["counts_after"]["UNSUPPORTED RUNTIME"]==75
 assert actual["counts_after"]["AVAILABLE AND VALIDATED"]==310
 assert actual["counts_after"]["AVAILABLE WITH LIMITED EVIDENCE"]==55
 assert actual["counts_after"]["REQUIRES NUMERICAL VALIDATION"]==123


def test_nominal_exact_fit_zero_survives_exports():
 """Zero deviance is a valid result, not an unevaluable statistic."""
 from core.irt_nominal_fit import nominal_g2,export_bundle
 x=np.tile(np.arange(4),10)[:,None]
 theta=np.repeat(np.arange(10,dtype=float),4)
 stat,tables=nominal_g2(x,theta,lambda z:np.full((len(z),1,4),.25))
 assert np.array_equal(stat,np.array([0.]))
 assert all(g["Observed"]==g["Expected"]for g in tables[0])
 table=pd.DataFrame({"Madde":["M1"],"Nominal G²":stat})
 excel,archive=export_bundle(table)
 assert pd.read_excel(io.BytesIO(excel))["Nominal G²"].iloc[0]==0
 with zipfile.ZipFile(io.BytesIO(archive))as z:
  assert pd.read_csv(z.open("Nominal_G2.csv"))["Nominal G²"].iloc[0]==0
