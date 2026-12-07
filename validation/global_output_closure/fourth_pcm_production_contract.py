import io,json,zipfile,hashlib
from pathlib import Path
import numpy as np,pandas as pd,pytest
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[2]
def data(stream=0):
 r=np.random.default_rng(np.random.SeedSequence([20261207,4401,stream,0]));b=np.linspace(-1,1,8)[:,None]+[-.8,0,.8];t=r.normal(size=500)
 p=softmax(t[:,None,None]*np.arange(4)[None,None,:]-np.pad(np.cumsum(b,1),((0,0),(1,0)))[None,:,:],2)
 return(r.random((500,8,1))>np.cumsum(p,2)).sum(2).astype(float)
def archived(profile):
 from core.equating_link_uncertainty import archived_pcm_form
 d=Path("validation-output/pcm_frozen")/profile;p=json.loads((d/"NATIVE_ITEM_POINT.json").read_text());x=data()
 if profile=="partial":x[(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0]=np.nan
 assert hashlib.sha256(x.tobytes()).hexdigest()==json.loads((d/"CLAIM.json").read_text())["response_sha256"]
 out=archived_pcm_form("X");out.fit.model.set_parameters(steps=np.asarray(p["parameters"]["steps"]));out.fit.log_likelihood=p["logLik"];out.fit.n_iterations=p["iterations"];out.fit.converged=p["converged"]
 return x,out,d
@pytest.mark.parametrize("profile",["complete","partial"])
def test_saved_R_points_and_exports(profile,monkeypatch):
 import mirt
 from core.pcm_qualified_intervals import intervals
 from reports.pcm_qualified_report import exports
 def forbidden(*a,**k):raise AssertionError("No refit of saved evidence")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 x,out,d=archived(profile);v=intervals(out,x,list("ABCDEFGH"),population_declared=True)
 V=np.asarray(json.loads((d/"R_INFORMATION.json").read_text())["covariance"]);C=v["tables"]["PCM_Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);s=np.sqrt(np.diag(V))
 assert np.max(abs(C-V)/np.outer(s,s))<=.001
 assert np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))
 files=exports(v);tab=v["tables"]["PCM_Adim_GA"].select_dtypes(include="number")
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(files["xlsx"]),sheet_name="PCM_Adim_GA")[tab.columns],tab,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(files["zip"]))as z:np.testing.assert_allclose(pd.read_csv(z.open("PCM_Adim_GA.csv"))[tab.columns],tab,atol=1e-12,rtol=0)
def test_refusals_and_old_default():
 from core.pcm_qualified_intervals import intervals
 from core.polytomous_certification import ci_status
 x,out,_=archived("partial")
 with pytest.raises(ValueError):intervals(out,x,list("ABCDEFGH"))
 bad=x.copy();bad[0,0]=0
 with pytest.raises(ValueError):intervals(out,bad,list("ABCDEFGH"),population_declared=True)
 p=out.fit.model.parameters["steps"].copy();p[0,0]+=.2;out.fit.model.set_parameters(steps=p)
 with pytest.raises(ValueError):intervals(out,x,list("ABCDEFGH"),population_declared=True)
 assert ci_status("PCM","steps",500,"ML",out.solver_settings,None,8,4)=="NOT CERTIFIED"
def test_proof_and_kernel_assets():
 from core.reproducible import _runtime_assets
 paths={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.pcm_qualified_intervals",function="intervals")])}
 assert "core/pcm_observed_information.py"in paths
 assert(ROOT/"core/pcm_observed_information.py").read_bytes()==(ROOT/"validation/global_output_closure/fourth_pcm_information.py").read_bytes()
def test_genuine_firstclick_replay_and_no_refit(tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 x=data(2);x[(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0]=np.nan
 items=list("ABCDEFGH");frame=pd.DataFrame(x+1,columns=items);calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**k):calls.append(1);return real(*a,**k)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120);page="MTK: Python mirt PCM"
 for k,v in dict(raw_df=frame,scored_df=None,item_cols=items,id_col=None,group_col=None,nav_page=page,is_dichotomous=False).items():app.session_state[k]=v
 app.session_state["python_mirt_solver_advanced_PCM"]=True
 for k,v in dict(max_iter=1000,tol=1e-8,n_quadpts=61).items():app.session_state["python_mirt_solver_PCM_"+k]=v
 app.run();app.checkbox(key="pcm_registered_population_declared").check().run();app.button(key="python_mirt_start_PCM").click().run()
 assert not app.exception,[e.value for e in app.exception];assert calls==[1]
 saved=app.session_state["python_mirt_fit_PCM"];c=saved["qualified_PCM_CI"];rec=app.session_state["_repro_pages"][page]
 assert not rec.errors,rec.errors
 idx=[i for i,z in enumerate(rec.calls)if z["module"]=="core.pcm_qualified_intervals"and z["function"]=="intervals"];assert len(idx)==1
 tab=c["value"]["tables"]["PCM_Adim_GA"].select_dtypes(include="number")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx[0])+']["tables"]["PCM_Adim_GA"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab,atol=1e-8,rtol=0)
 assert {"pcm_qualified_docx","pcm_qualified_xlsx","pcm_qualified_zip"}<={d.key for d in app.get("download_button")}
 with zipfile.ZipFile(io.BytesIO(c["exports"]["zip"]))as z:assert any(n.endswith(".py")for n in z.namelist())
 app.run();assert not app.exception and calls==[1]
 app.radio(key="python_mirt_person_method_PCM").set_value("WLE").run();assert not app.exception and calls==[1]
 print("FOURTH_PCM_SOFTWARE="+json.dumps(dict(passed=True,primary_fit_calls=2,numeric_replay_atol=1e-8,no_refit=True,R=0,scientific_fits=0)))
