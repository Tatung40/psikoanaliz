import io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
PILOT=ROOT/"validation-output/binwald_production/pilot"
COMBOS=[(c,e)for c in("1PL_fixed","1PL_common","2PL")for e in("ML","MAP")]
def fit(case,est,x):
 from validation.global_output_closure.binwald_pilot import fit as f
 return f(case,est,x)
def pilot_data(case):
 import hashlib
 from validation.global_output_closure.binwald_pilot import generate,PROFILES
 x=generate(case,[20261208,7301,0,PROFILES.index(case)]);claim=json.loads((PILOT/(case+"_ML")/"CLAIM.json").read_text())
 assert hashlib.sha256(x.tobytes()).hexdigest()==claim["response_sha256"];return x
def names(J):return["I%02d"%(j+1)for j in range(J)]
@pytest.mark.parametrize("case,est",COMBOS)
def test_reused_actual_R_parity_on_pilot_data_and_exports(case,est):
 """Reuses archived 6/6 actual mirt1.48 pilot references (run 48124563912); no R execution."""
 from core.binary_qualified_intervals import intervals
 from reports.binary_qualified_report import exports
 d=PILOT/(case+"_"+est);x=pilot_data(case);r=json.loads((d/"R_INFORMATION.json").read_text());assert r["passed"]
 out=fit(case,est,x);fresh=intervals(out,x,names(x.shape[1]),population_declared=True,population_profile=case)
 ropt=json.loads((d/"R_OPTIM_RAW.json").read_text())
 assert np.max(abs(fresh["tables"]["Ikili_GA"]["Kestirim"].to_numpy()-np.asarray(ropt["par"])))<=.001
 from core.binary_observed_information import evaluate,prepare
 q,w=np.polynomial.hermite.hermgauss(61)
 fv=fresh["tables"]["Ikili_GA"]["Kestirim"].to_numpy()
 ll,lp,_=evaluate(case,est,fv,prepare(x),q*np.sqrt(2),w/np.sqrt(np.pi),False)
 assert abs(ll+lp+ropt["value"])<=.001
 # Recompute R parity at its exact archived Native center, without a fit.
 import copy
 from core.binary_observed_information import unpack
 frozen=copy.deepcopy(out);center=np.asarray(r["center"])
 a,bb=unpack(case,center,x.shape[1])
 kw = dict(difficulty=bb) if case == "1PL_fixed" else dict(discrimination=a, difficulty=bb)
 frozen.fit.model.set_parameters(**kw)
 py=json.loads((d/"Python_INFORMATION.json").read_text());assert py["preflight"]
 assert np.max(abs(center-np.asarray(py["center"])))<=1e-12
 frozen.fit.log_likelihood=py["common_logLik"]
 v=intervals(frozen,x,names(x.shape[1]),population_declared=True,population_profile=case)
 C=v["tables"]["Ikili_Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);V=np.asarray(r["covariance"]);s=np.sqrt(np.diag(V))
 assert np.max(abs(C-V)/np.outer(s,s))<=.001 and np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*s)
 assert np.max(abs(v["tables"]["Ikili_GA"]["Kestirim"].to_numpy()-np.asarray(r["center"])))<=1e-12
 assert v["metadata"]["Özgün protokol sonucu"]=="INCOMPLETE — ZERO QUALIFICATION"and"NOT independent"in v["metadata"]["Kanıt sınıfı"]
 files=exports(v);tab=v["tables"]["Ikili_GA"].select_dtypes(include="number")
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(files["xlsx"]),sheet_name="Ikili_GA")[tab.columns],tab,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(files["zip"]))as z:
  np.testing.assert_allclose(pd.read_csv(z.open("Ikili_GA.csv"))[tab.columns],tab,atol=1e-12,rtol=0);assert"Kanit_Gecmisi.csv"in z.namelist()
def test_refusals_and_evidence_gate(monkeypatch,tmp_path):
 tmp=tmp_path
 import core.binary_qualified_intervals as B
 from validation.global_output_closure.binwald_pilot import generate
 x=generate("2PL",[20261208,7301,2,0]);out=fit("2PL","ML",x);n=names(10)
 with pytest.raises(ValueError):B.intervals(out,x,n)
 with pytest.raises(ValueError):B.intervals(out,x,n,population_declared=True,population_profile="1PL_fixed")
 bad=x.copy();i=np.argwhere(np.isnan(bad))[0];bad[tuple(i)]=0
 with pytest.raises(ValueError):B.intervals(out,bad,n,population_declared=True,population_profile="2PL")
 p=dict(out.fit.model.parameters);out.fit.model.set_parameters(difficulty=np.asarray(p["difficulty"])+.2)
 with pytest.raises(ValueError):B.intervals(out,x,n,population_declared=True,population_profile="2PL")
 B._proof()
 import shutil
 for a in B.ASSETS:(tmp/a).parent.mkdir(parents=True,exist_ok=True);shutil.copy(ROOT/a,tmp/a)
 e=json.loads((tmp/B.ASSETS[0]).read_text());e["all_blocks_passed"]=False;(tmp/B.ASSETS[0]).write_text(json.dumps(e))
 monkeypatch.setattr(B,"ROOT",tmp)
 with pytest.raises(ValueError):B._proof()
def test_kernel_identity_and_runtime_assets():
 from core.reproducible import _runtime_assets
 assert(ROOT/"core/binary_observed_information.py").read_bytes()==(ROOT/"validation/global_output_closure/binwald_information.py").read_bytes()
 paths={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.binary_qualified_intervals",function="intervals")])}
 assert {"core/binary_observed_information.py","validation/global_output_closure/MASTER_BINWALD_AMENDED_EVIDENCE.json","validation/global_output_closure/MASTER_BINWALD_CONFIRMATION_EVIDENCE.json","validation/global_output_closure/BINWALD_COMPLETION_AMENDMENT.json"}<=paths
def test_genuine_firstclick_replay_and_no_refit(tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 from validation.global_output_closure.binwald_pilot import generate
 x=generate("1PL_common",[20261208,7301,2,1]);items=names(10);frame=pd.DataFrame(x,columns=items);calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**k):calls.append(1);return real(*a,**k)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=180);page="MTK: Python mirt 1PL"
 for k,v in dict(raw_df=frame,scored_df=None,item_cols=items,id_col=None,group_col=None,nav_page=page,is_dichotomous=True).items():app.session_state[k]=v
 app.session_state["python_mirt_solver_advanced_1PL"]=True
 for k,v in dict(max_iter=1000,tol=1e-8,n_quadpts=61).items():app.session_state["python_mirt_solver_1PL_"+k]=v
 app.session_state["python_mirt_estimation_1PL"]="MAP"
 app.run();assert not app.exception,[e.value for e in app.exception]
 app.checkbox(key="binary_registered_population_declared_1PL_common").check().run();app.button(key="python_mirt_start_1PL").click().run()
 assert not app.exception,[e.value for e in app.exception];assert calls==[1]
 saved=app.session_state["python_mirt_fit_1PL"];c=saved["qualified_binary_CI"];rec=app.session_state["_repro_pages"][page]
 assert not rec.errors,rec.errors
 idx=[i for i,z in enumerate(rec.calls)if z["module"]=="core.binary_qualified_intervals"and z["function"]=="intervals"];assert len(idx)==1
 tab=c["value"]["tables"]["Ikili_GA"].select_dtypes(include="number")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx[0])+']["tables"]["Ikili_GA"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab,atol=1e-8,rtol=0)
 assert {"binary_qualified_docx","binary_qualified_xlsx","binary_qualified_zip"}<={d.key for d in app.get("download_button")}
 with zipfile.ZipFile(io.BytesIO(c["exports"]["zip"]))as z:assert any(n.endswith(".py")for n in z.namelist())
 app.run();assert not app.exception and calls==[1]
