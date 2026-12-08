"""Two frozen-center adapters and minimal genuine first-click numerical replay, no R."""
import io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
from mirt.results.fit_result import FitResult
from validation.global_output_batch6.production_contract import _mirt_replay
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/mega_scientific_closure_ii"
def grm_archived():
 from validation.mega_scientific_closure.scalar_contract import u_raw
 from core.irt_python_mirt_adapter import PythonMirtResult
 from core.irt_b14 import prepare_polytomous
 profile="partial_GRM_ML";cfg=json.loads(u_raw(profile,"CONFIG.json"));fit=FitResult.from_dict(json.loads(u_raw(profile,"NATIVE_FIT.json")))
 x,labels=prepare_polytomous(pd.read_csv(ROOT/cfg["source"]),"GRM")
 x=pd.DataFrame(x).reset_index(drop=True).astype(float).mask(np.asarray(cfg["mask"],bool))
 out=PythonMirtResult("python_mirt","GRM",len(x),x.shape[1],4,fit,estimation="ML",solver_settings=cfg["settings"]);out.masked_profile=cfg
 return x,out,cfg
def nominal_archived():
 archive=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"];cfg=json.loads(archive["NRM/settings.json"]);payload=json.loads(archive["NRM/Python/fit.json"]);fit=FitResult.from_dict(payload);x=pd.read_csv(io.StringIO(archive["NRM/data.csv"]))
 return dict(model="NRM",fit=fit,coded=x,labels=tuple(cfg["category_labels"]),pattern=np.asarray(cfg["pattern"],bool),covariance=np.asarray(payload["latent_covariance"]),settings={k:cfg[k]for k in("n_quadpts","max_iter","tol")},correlated="full",exploratory=False,syntax=cfg["syntax"])
@pytest.mark.parametrize("name",("GRM","NRM3D"))
def test_cached_actual_full_covariance_R_and_exports(name,monkeypatch):
 import mirt
 def forbidden(*a,**k):raise AssertionError("Frozen scientific fit must not be recalibrated")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 if name=="GRM":
  from core.irt_masked_univariate import curvature,observed_EAP
  from core.irt_python_mirt_report import build_report
  from reports.irt_masked_report import exports
  x,out,cfg=grm_archived();old={k:np.asarray(v).copy()for k,v in out.fit.model.parameters.items()}
  z=curvature(out,x.to_numpy(),list(x));proof=json.loads((HERE/"GRM_INFORMATION.json").read_text())["models"]["partial_GRM_ML"]
  C=z["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);V=np.asarray(proof["R"]["covariance"]);report=build_report(out,model="GRM",items=list(x),labels=tuple(cfg["labels"]))
  people=observed_EAP(out,x.to_numpy(),list(range(len(x))));b=exports(report,z,x,people,list(range(len(x))))
  np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Ortak_Kovaryans").iloc[:,1:],C,atol=1e-12,rtol=0)
  with zipfile.ZipFile(io.BytesIO(b["zip"]))as q:
   np.testing.assert_allclose(pd.read_csv(q.open("Ortak_Kovaryans.csv")).iloc[:,1:],C,atol=1e-12,rtol=0)
   np.testing.assert_array_equal(pd.read_csv(q.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
  x.iloc[0,:]=np.nan;blank=observed_EAP(out,x.to_numpy(),list(range(len(x))))
  assert blank.loc[0,["Yetenek (θ)","SH (θ)"]].isna().all()
  for k,a in old.items():np.testing.assert_array_equal(a,out.fit.model.parameters[k])
 else:
  from core.irt_mirt_3d_information import enrich
  import validation.mega_scientific_closure_ii.joint_kernel as kernel
  from reports.irt_multidim_report import downloads
  out=nominal_archived();old={k:np.asarray(v).copy()for k,v in out["fit"].model.parameters.items()};z=enrich(out,dict(metadata={},tables={}))
  assert"Joint_parameter_SD"in z["tables"],z["metadata"]
  C=z["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float);proof=json.loads((HERE/"NOMINAL_INFORMATION.json").read_text())["models"]["NRM"];V=np.asarray(proof["R"]["covariance"])
  assert C.shape==(75,75)and np.any(abs(C[:-3,-3:])>0)
  assert z["tables"]["Joint_parameter_SD"].Parametre.iloc[-3:].tolist()==["rho12","rho13","rho23"]
  report={"metadata":dict(z["metadata"],Model="NRM",N=350,Dimensions=3,Converged=True,Inferential_status="WITHHELD",Limitations=z["metadata"]["Joint_information_note"]),"tables":dict(z["tables"])}
  report["tables"]["Parameters"]=z["tables"]["Joint_parameter_SD"][["Parametre","Kestirim"]]
  b=downloads(report)
  with zipfile.ZipFile(io.BytesIO(b["zip"]))as q:
   exported=pd.read_csv(q.open("Joint_parameter_covariance.csv"));numeric_columns=list(z["tables"]["Joint_parameter_covariance"].columns[1:])
   assert {"Report_Status","Report_Inferential_Status","Report_Limitations","Report_Engine"}<=set(exported)
   assert exported["Report_Inferential_Status"].eq("WITHHELD").all()
   assert exported["Report_Limitations"].eq(z["metadata"]["Joint_information_note"]).all()
   np.testing.assert_allclose(exported[numeric_columns],C,atol=1e-12,rtol=0)
  for k,a in old.items():np.testing.assert_array_equal(a,out["fit"].model.parameters[k])
  monkeypatch.setattr(kernel,"hessian",forbidden)
  assert enrich(out,z)["tables"]["Joint_parameter_SD"]is z["tables"]["Joint_parameter_SD"]
  out["coded"]=out["coded"].iloc[:-1]
  assert"Joint_parameter_SD"not in enrich(out,z)["tables"]
 s=np.sqrt(np.diag(V));assert C.shape==V.shape
 assert np.max(abs(C-V)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))
def test_GRM_first_click_exports_replay_and_WLE_switch(tmp_path,monkeypatch):
 import validation.mega_scientific_closure.scalar_contract as legacy
 original=legacy.u_archived
 monkeypatch.setattr(legacy,"u_archived",lambda profile:grm_archived()if profile=="partial_GRM_ML"else original(profile))
 legacy.test_scalar_first_click_downloads_numerical_replay_and_method_switch("GRM","partial_GRM_ML",tmp_path,monkeypatch)
def test_nominal_first_click_actual_exports_replay_no_refit(tmp_path,monkeypatch):
 name="NRM"
 import zipfile
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 import ui.irt_multidim_view as view
 archive=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"];x=pd.read_csv(io.StringIO(archive[name+"/data.csv"]));items=list(x);frame=x.copy()if name in("2PL","Rasch")else x+1
 ids=[f"Batch7P{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids);calls=[];real=view.fit
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(name);return real(*a,**kw)
 monkeypatch.setattr(view,"fit",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=360);page="Çok Boyutlu MTK (MIRT)"
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,is_dichotomous=name in("Rasch","2PL"),nav_page=page,md_model=name,md_id="PersonID",md_dims=3,md_corr="Tümü",md_quad_3=15,md_iter=3000,md_tol=1e-9,md_labels="1,2,3,4")
 for k,v in state.items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 saved=app.session_state[view.KEY];result=saved["result"]
 target=ROOT/"validation-output/megaII-software";target.mkdir(parents=True,exist_ok=True)
 (target/f"COLD_{name}.json").write_text(json.dumps(dict(metadata=result["metadata"],fit=saved["outcome"]["fit"].to_dict(include_standard_errors=False),settings=saved["outcome"]["settings"]),default=str))
 assert calls==[name]
 assert result["metadata"]["Inferential_status"]=="WITHHELD"and result["tables"]["EAP"].ID.tolist()==ids
 available="Joint_parameter_SD"in result["tables"]
 if not available:
  # A converged EM stop is not the prospectively required stationarity gate.
  assert result["metadata"]["Converged"]
  assert result["metadata"]["Joint_information_refusal"]=="Full joint stationarity/likelihood gate failed"
  assert result["metadata"]["Joint_information_score_per_person"]>1e-5
  assert result["metadata"]["Joint_information_likelihood_identity"]<=1e-6
  assert "Joint_parameter_covariance"not in result["tables"]
 table_name="Joint_parameter_SD"if available else"Parameters"
 tab=result["tables"][table_name];numeric=list(tab.select_dtypes(include="number").columns);expected=tab[numeric].to_numpy(float);exports=saved["bundle"]
 cov=result["tables"].get("Joint_parameter_covariance")
 (target/f"ACCEPTANCE_{name}.json").write_text(json.dumps(dict(model=name,first_click=True,item_fit_calls=1,uncertainty_available=available,score_per_person=result["metadata"].get("Joint_information_score_per_person"),replay_pending=True)))

 book=pd.read_excel(io.BytesIO(exports["xlsx"]),sheet_name=table_name);np.testing.assert_allclose(book[numeric],expected,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(exports["zip"]))as z:
  data=pd.read_csv(z.open(table_name+".csv"));np.testing.assert_allclose(data[numeric],expected,atol=1e-12,rtol=0)
  if available:
   data=pd.read_csv(z.open("Joint_parameter_covariance.csv"));np.testing.assert_allclose(data[list(cov.columns[1:])],cov.iloc[:,1:],atol=1e-12,rtol=0)
  else:assert "Joint_parameter_SD.csv"not in z.namelist()and"Joint_parameter_covariance.csv"not in z.namelist()
 word=app.session_state["_academic_history"][page]["docx"];doc=Document(io.BytesIO(word))
 assert any(set(numeric)<={cell.text for cell in t.rows[0].cells}for t in doc.tables)
 if not available:assert not any("Ortak eğrilik SS"in[cell.text for cell in t.rows[0].cells]for t in doc.tables)
 assert {"academic_word","repro_py","repro_zip"}<={b.key for b in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit")==1;idx=next(i for i in reversed(range(len(names)))if names[i]in("decorate_native","refresh_policy"))
 tail='import json\nr=results['+str(idx)+']\n'
 if not available:tail+='assert "Joint_parameter_SD"not in r["tables"]\nassert r["metadata"]["Joint_information_score_per_person"]>1e-5\n'
 tail+='json.dump(r["tables"]['+repr(table_name)+'].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n'
 _mirt_replay(rec,tmp_path,tail,name)
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),expected,atol=1e-8,rtol=0)
 (target/f"ACCEPTANCE_{name}.json").write_text(json.dumps(dict(model=name,first_click=True,item_fit_calls=1,uncertainty_available=available,score_per_person=result["metadata"].get("Joint_information_score_per_person"),numerical_replay=True)))
 app.run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is word
 app.selectbox(key="md_plot_item").select(items[1]).run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is not word
 assert not app.session_state["_repro_pages"][page].errors

def test_preserved_unsupported_profiles_and_inference():
 from core.irt_masked_univariate import _profile,SETTINGS
 for model,est,shape,C in(("GPCM","ML",(499,8),4),("3PL","MAP",(2999,12),None),("GRM","MAP",(500,8),4),("GRM","ML",(499,8),4)):
  with pytest.raises(ValueError):_profile(model,False,est,shape,SETTINGS,C)
 # The exact ML profile now has independent R and real production evidence; MAP remains unsupported.
 assert _profile("3PL",False,"ML",(3000,12),SETTINGS,None)["case"]=="3PL"
 from core.irt_mirt_3d_information import enrich
 out=nominal_archived();out["missing"]={"partial":True}
 assert"Joint_parameter_SD"not in enrich(out,dict(metadata={},tables={}))["tables"]
def test_runtime_assets_and_new_postprocess_classification():
 from core.reproducible import _runtime_assets
 from core.academic_screen_results import POSTPROCESS
 assert"core.irt_mirt_3d_nominal_information"in POSTPROCESS
 files={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.irt_mirt_production",function="decorate_native"),dict(module="core.irt_masked_univariate",function="curvature")])}
 assert{"validation/mega_scientific_closure_ii/GRM_INFORMATION.json","validation/mega_scientific_closure_ii/GRM_EAP.json","validation/mega_scientific_closure_ii/NOMINAL_INFORMATION.json","validation/mega_scientific_closure_ii/joint_kernel.py"}<=files
