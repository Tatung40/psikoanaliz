"""Original four partial 4PL MAP runtime cells: archived actual R v3 matrices, real UI/export/replay, no R rerun."""
import io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/"validation-output/map4pl_production"
S4=dict(max_iter=50000,tol=1e-10,n_quadpts=61)
def data():
 from validation.global_output_closure.map4pl_driver import data as d
 x=d();x.columns=[f"M{j+1}"for j in range(12)];return x
_cache={}
def fitted():
 if"o"not in _cache:
  from core.irt_masked_univariate import fit_partial
  x=data();_cache["o"]=(x,fit_partial(x.to_numpy(),model="4PL",estimation="MAP",**S4))
 return _cache["o"]
def test_registered_point_actual_R_full_matrix_and_exports():
 from core.irt_masked_univariate import curvature,observed_EAP
 from core.irt_python_mirt_report import build_report
 from reports.irt_masked_report import exports
 ev=json.loads((ROOT/"validation/global_output_closure/MAP4PL_INFORMATION_EVIDENCE.json").read_text());assert ev["models"]["partial_4PL_MAP"]["passed"]
 point=json.loads(next(BASE.rglob("NATIVE_ITEM_POINT.json")).read_text());pt=point["parameters"];R=json.loads(next(BASE.rglob("R_INFORMATION.json")).read_text());assert R["passed"]
 x,out=fitted();p=out.fit.model.parameters
 # Fresh calibration is gated against the independent cold R calibration using
 # the original parameter/objective thresholds, not bitwise refit equality.
 fresh=curvature(out,x.to_numpy(),list(x))
 ropt=json.loads(next(BASE.rglob("R_OPTIM_RAW.json")).read_text())
 v=np.concatenate([np.asarray(p[k])for k in("discrimination","difficulty","guessing","upper")])
 assert max(abs(v-np.asarray(ropt["par"])))<=.001
 assert abs(fresh["metadata"]["Amaç"]+ropt["value"])<=.001
 # R information was evaluated at the archived Native center. Restore only that
 # completed item point for the fixed-center information comparison; no fit.
 import copy
 frozen=copy.deepcopy(out);frozen.fit.model.set_parameters(**{k:np.asarray(z)for k,z in pt.items()})
 frozen.fit.log_likelihood=point["logLik"];frozen.fit.converged=point["converged"]
 restored=np.concatenate([np.asarray(frozen.fit.model.parameters[k])for k in("discrimination","difficulty","guessing","upper")])
 assert max(abs(restored-np.asarray(R["center"])))<=1e-12
 val=curvature(frozen,x.to_numpy(),list(x));C=val["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);ref=np.asarray(R["covariance"]);rs=np.asarray(R["SE"])
 assert C.shape==ref.shape==(48,48)and np.max(abs(C-ref)/np.outer(rs,rs))<=.001 and np.all(abs(np.sqrt(np.diag(C))-rs)<=1e-5+.001*abs(rs))
 tab=val["tables"]["Madde_Egrilik_SS"];assert [q.rsplit(":",1)[1]for q in tab.Parametre]==["a"]*12+["b"]*12+["c"]*12+["d"]*12 and val["metadata"]["GA_p"]=="WITHHELD"
 people=observed_EAP(out,x.to_numpy(),range(len(x)))
 assert people["Yetenek (θ)"].isna().all()and people["SH (θ)"].isna().all()
 assert people["Belirsizlik türü"].str.contains("WITHHELD").all()
 report=build_report(out,model="4PL",items=list(x),labels=());assert not report.errors,report.errors
 bundle=exports(report,val,x,people,list(range(len(x))))
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Ortak_Kovaryans").iloc[:,1:],C,atol=1e-12,rtol=0)
 from core.reproducible import _runtime_assets
 a={str(q.relative_to(ROOT))for q in _runtime_assets([dict(module="core.irt_masked_univariate",function="curvature")])}
 assert {"validation/global_output_closure/MAP4PL_INFORMATION_EVIDENCE.json","core/map4pl_observed_information.py"}<=a
 assert(ROOT/"core/map4pl_observed_information.py").read_bytes()==(ROOT/"validation/global_output_closure/map4pl_information.py").read_bytes()
def test_scope_and_boundary_guards():
 from core.irt_masked_univariate import _profile,SETTINGS,curvature
 assert _profile("4PL",False,"MAP",(3000,12),S4)["case"]=="4PL"
 for est,shape,st in(("ML",(3000,12),S4),("MAP",(2999,12),S4),("MAP",(3000,12),SETTINGS),("MAP",(3000,12),dict(S4,tol=1e-8))):
  with pytest.raises(ValueError):_profile("4PL",False,est,shape,st)
 import copy
 x,out=fitted();o=copy.deepcopy(out);p=o.fit.model.parameters;d=np.asarray(p["upper"]).copy();d[0]=.99999
 o.fit.model.set_parameters(discrimination=p["discrimination"],difficulty=p["difficulty"],guessing=p["guessing"],upper=d)
 with pytest.raises(ValueError):curvature(o,x.to_numpy(),list(x))
def test_real_first_click_exports_replay_no_refit(tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 x=data();items=list(x);frame=x.copy();frame.insert(0,"PersonID",[f"P4{i:04}"for i in range(len(x))]);calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**k):calls.append(1);return real(*a,**k)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=300);page="MTK: Python mirt 4PL"
 for k,v in dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,nav_page=page,is_dichotomous=True).items():app.session_state[k]=v
 app.session_state["python_mirt_estimation_4PL"]="MAP";app.session_state["python_mirt_solver_advanced_4PL"]=True
 for k,v in S4.items():app.session_state["python_mirt_solver_4PL_"+k]=v
 app.run();app.button(key="python_mirt_start_4PL").click().run()
 assert not app.exception,[e.value for e in app.exception];assert calls==[1]
 saved=app.session_state["python_mirt_fit_4PL"];val=saved["masked_curvature"]["result"];tab=val["tables"]["Madde_Egrilik_SS"];num=list(tab.select_dtypes(include="number"))
 assert len(tab)==48 and {"masked_export_docx_4PL","masked_export_xlsx_4PL","masked_export_zip_4PL"}<={d.key for d in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit_partial")==1;idx=names.index("curvature")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+']["tables"]["Madde_Egrilik_SS"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[num],atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==[1]
