"""Original three partial 3PL MAP runtime cells: actual R matrices, real UI/export/replay, no R rerun."""
import copy,io,json,time,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"validation-output/map3pl_production"
def archived():
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 paths=list((BASE/"original").rglob("partial_3PL_MAP/CONFIG.json"));assert len(paths)==1
 d=paths[0].parent;cfg=json.loads((d/"CONFIG.json").read_text())
 fit=FitResult.from_dict(json.loads((d/"NATIVE_FIT.json").read_text()))
 x=pd.read_csv(d/"data.csv")
 out=PythonMirtResult("python_mirt","3PL",len(x),x.shape[1],None,fit,estimation="MAP",solver_settings=cfg["settings"]);out.masked_profile=cfg
 return x,out,cfg
def test_archived_actual_R_full_matrix_exports_and_immutable_fit(monkeypatch):
 import mirt
 from core.irt_masked_univariate import curvature,observed_EAP
 from core.irt_python_mirt_report import build_report
 from reports.irt_masked_report import exports
 def forbidden(*a,**k):raise AssertionError("Archived calibration must not repeat")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 evidence=json.loads((ROOT/"validation/global_output_closure/MAP3PL_INFORMATION_EVIDENCE.json").read_text())
 actual=json.loads((BASE/"summary/COMPARISON.json").read_text());assert actual==evidence["comparison"] and actual["passed"]
 R=json.loads((BASE/"R/R_INFORMATION.json").read_text());assert R["passed"]
 x,out,cfg=archived();before=copy.deepcopy(out.fit.to_dict(include_standard_errors=False))
 val=curvature(out,x.to_numpy(),list(x));C=val["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);ref=np.asarray(R["covariance"]);rs=np.asarray(R["SE"])
 assert C.shape==ref.shape==(36,36)
 assert np.max(abs(C-ref)/np.outer(rs,rs))<=.001
 assert np.all(abs(np.sqrt(np.diag(C))-rs)<=1e-5+.001*abs(rs))
 tab=val["tables"]["Madde_Egrilik_SS"];assert len(tab)==36 and [p.rsplit(":",1)[1]for p in tab.Parametre]==["a"]*12+["b"]*12+["c"]*12
 assert val["metadata"]["GA_p"]=="WITHHELD"
 people=observed_EAP(out,x.to_numpy(),range(len(x)));assert people[["Yetenek (θ)","SH (θ)"]].isna().all().all() and people["Belirsizlik türü"].str.contains("WITHHELD").all()
 report=build_report(out,model="3PL",items=list(x),labels=());assert not report.errors,report.errors
 bundle=exports(report,val,x,people,list(range(len(x))))
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Ortak_Kovaryans").iloc[:,1:],C,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  np.testing.assert_allclose(pd.read_csv(z.open("Ortak_Kovaryans.csv")).iloc[:,1:],C,atol=1e-12,rtol=0)
  np.testing.assert_array_equal(pd.read_csv(z.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
 assert out.fit.to_dict(include_standard_errors=False)==before
 from core.reproducible import _runtime_assets
 assets={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.irt_masked_univariate",function="fit_partial"),dict(module="core.irt_masked_univariate",function="curvature")])}
 assert "validation/global_output_closure/MAP3PL_INFORMATION_EVIDENCE.json"in assets
def test_original_scope_stationarity_and_boundary_guards():
 from core.irt_masked_univariate import _profile,SETTINGS,curvature
 assert _profile("3PL",False,"MAP",(3000,12),SETTINGS)["estimation"]=="MAP"
 for model,est,shape,C in(("3PL","MAP",(2999,12),None),("3PL","MAP",(3000,12),3),("4PL","MAP",(3000,12),None),("4PL","ML",(3000,12),None)):
  with pytest.raises(ValueError):_profile(model,False,est,shape,SETTINGS,C)
 x,out,_=archived();p=out.fit.model.parameters;g=np.asarray(p["guessing"]).copy();g[0]=0
 out.fit.model.set_parameters(discrimination=p["discrimination"],difficulty=p["difficulty"],guessing=g)
 with pytest.raises(ValueError):curvature(out,x.to_numpy(),list(x))
 x,out,_=archived();p=out.fit.model.parameters;b=np.asarray(p["difficulty"]).copy();b[0]+=.2
 out.fit.model.set_parameters(discrimination=p["discrimination"],difficulty=b,guessing=p["guessing"])
 with pytest.raises(ValueError):curvature(out,x.to_numpy(),list(x))
def test_real_first_click_all_exports_fresh_replay_and_no_refit(tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 from docx import Document
 x,_,cfg=archived();items=list(x);frame=x.copy();ids=[f"Partial3PLMAP{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids)
 calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**k):calls.append("3PL");return real(*a,**k)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240);page="MTK: Python mirt 3PL"
 for k,v in dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,nav_page=page,is_dichotomous=True).items():app.session_state[k]=v
 app.session_state["python_mirt_estimation_3PL"]="MAP";app.session_state["python_mirt_solver_advanced_3PL"]=True
 for k,v in cfg["settings"].items():app.session_state["python_mirt_solver_3PL_"+k]=v
 app.run();app.button(key="python_mirt_start_3PL").click().run()
 assert not app.exception,[e.value for e in app.exception];assert calls==["3PL"]
 saved=app.session_state["python_mirt_fit_3PL"];val=saved["masked_curvature"]["result"];tab=val["tables"]["Madde_Egrilik_SS"];numeric=list(tab.select_dtypes(include="number"));bundle=saved["masked_exports"]
 assert len(tab)==36 and val["metadata"]["GA_p"]=="WITHHELD"
 assert {"masked_export_docx_3PL","masked_export_xlsx_3PL","masked_export_zip_3PL","repro_py","repro_zip"}<={d.key for d in app.get("download_button")}
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Madde_Egrilik_SS")[numeric],tab[numeric],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  np.testing.assert_array_equal(pd.read_csv(z.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
  person=pd.read_csv(z.open("Kisi_Yetenekleri.csv"));assert person.Birey.tolist()==ids and person[["Yetenek (θ)","SH (θ)"]].isna().all().all()
 doc=Document(io.BytesIO(bundle["docx"]));assert any("Parametre"in[c.text for c in t.rows[0].cells]for t in doc.tables)
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit_partial")==1;idx=names.index("curvature")
 tail='import json\njson.dump(results['+str(idx)+']["tables"]["Madde_Egrilik_SS"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n'
 started=time.perf_counter();replay(rec,tmp_path,tail,diagnostic=True)
 timing=dict(replay_including_bundle_seconds=time.perf_counter()-started,deadline_seconds=60,target_seconds=48)
 (BASE/"REPLAY_TIMING.json").write_text(json.dumps(timing,indent=2)+"\n")
 print("MAP3PL_REPLAY_TIMING="+json.dumps(timing),flush=True)
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[numeric],atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==["3PL"] and app.session_state["python_mirt_fit_3PL"]["masked_exports"]["docx"]is bundle["docx"]
 app.radio(key="python_mirt_person_method_3PL").set_value("WLE").run()
 assert not app.exception and calls==["3PL"] and not app.session_state["_repro_pages"][page].errors

def test_bounded_kernel_cost_and_bitwise_reference_without_refitting():
 import time,types
 from validation.source_reversal import original_bytes
 from validation.mega_scientific_closure import univariate_kernel as current
 from validation.global_output_batch5.joint_kernel import hessian
 old=types.ModuleType("_original_univariate_kernel")
 exec(compile(original_bytes(ROOT,"validation/mega_scientific_closure/univariate_kernel.py"),"<exact original kernel>","exec"),old.__dict__)
 x,out,cfg=archived();v=current.vector(cfg,out.fit.model.parameters)
 z,w=np.polynomial.hermite.hermgauss(61);z=z*np.sqrt(2);w=w/np.sqrt(np.pi)
 points=[]
 for i in range(len(v)):
  p=v.copy();p[i]+=.005*max(abs(v[i]),.1);p[(i+1)%len(v)]-=.005*max(abs(v[(i+1)%len(v)]),.1);points.append(p)
 # Exercise identical points and restoration after invalidating the per-item cache.
 points=[v.copy(),v.copy(),*points,v.copy()]
 times=[[],[]]
 for repeat in range(3):
  values={}
  for lane in ((0,1)if repeat%2==0 else(1,0)):
   module=(old,current)[lane];fun=module.function(cfg,copy.deepcopy(out.fit.model),x.to_numpy(),z,w)
   start=time.perf_counter();values[lane]=np.asarray([fun(p)for p in points]);times[lane].append(time.perf_counter()-start)
  assert values[0].tobytes()==values[1].tobytes()
 # Full existing R covariance test above remains required; this bounded submatrix
 # checks both unchanged Richardson step sizes without an extra calibration.
 def sub(module):
  fun=module.function(cfg,copy.deepcopy(out.fit.model),x.to_numpy(),z,w)
  def f(p):
   full=v.copy();full[:4]=p;return fun(full)
  return [hessian(f,v[:4],s)for s in(.01,.005)]
 for a,b in zip(sub(old),sub(current)):assert a.tobytes()==b.tobytes()
 report=dict(baseline=times[0],current=times[1],baseline_median=float(np.median(times[0])),current_median=float(np.median(times[1])),bitwise=True,new_fits=0)
 print("MAP3PL_BOUNDED_KERNEL_COST="+json.dumps(report),flush=True)
 assert report["current_median"]<report["baseline_median"],"No demonstrated kernel benefit"
