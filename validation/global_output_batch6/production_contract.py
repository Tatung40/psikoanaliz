"""Frozen R evidence + actual first-click/replay; no R execution or scientific fitting."""
import base64,hashlib,io,json,zipfile,zlib
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_batch6"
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
@pytest.mark.parametrize("name",NAMES)
def test_exact_pure_group_vectorization_against_R_and_direct_full_likelihood(name):
 from scipy.special import logsumexp
 from scipy.stats import multivariate_normal
 from core.irt_mirt_categorical_information import _pure_objective
 from validation.global_output_batch6.joint_kernel import joint_function,specification
 out=archived(name);m=out["fit"].model;x=out["coded"].to_numpy(int);grid=pd.read_csv(io.StringIO(raw(name,"integration.csv")));nodes=grid[["F1","F2"]].to_numpy();weight=grid.weight.to_numpy()
 p=m.probability(nodes);np.testing.assert_allclose(p,np.asarray(json.loads(raw(name,"R_INFORMATION.json"))["probability"]).transpose(1,0,2),atol=1e-10,rtol=0)
 lm=np.log(weight)+multivariate_normal.logpdf(nodes,cov=out["covariance"])-multivariate_normal.logpdf(nodes,cov=np.eye(2));lm-=logsumexp(lm)
 logs=sum(np.log(p[:,j,:][:,x[:,j]]).T for j in range(x.shape[1]));direct=float(logsumexp(logs+lm,axis=1).sum())
 blocks,_=specification(name,m,out["pattern"]);v=np.r_[blocks.ravel(),out["covariance"][0,1]]
 fast=_pure_objective(m,name,x,out["pattern"],nodes,weight);original=joint_function(m,name,x,out["pattern"],nodes,weight)
 assert abs(fast(v)-direct)<=1e-8 and abs(direct-out["fit"].log_likelihood)<=1e-6
 for sign in(-1.,1.):
  u=v+sign*1e-4*np.linspace(-1,1,len(v));assert abs(fast(u)-original(u))<=1e-8
@pytest.mark.parametrize("name",NAMES)
def test_actual_covariance_adapter_original_unchanged_cache_and_refusal(name,monkeypatch):
 from core.irt_mirt_categorical_information import enrich
 import validation.global_output_batch6.joint_kernel as kernel
 out=archived(name);before={k:np.asarray(v).copy()for k,v in out["fit"].model.parameters.items()}
 result=enrich(out,dict(metadata={},tables={}))
 Path("validation-output/batch6-software").mkdir(parents=True,exist_ok=True)
 Path(f"validation-output/batch6-software/REFERENCE_{name}.json").write_text(json.dumps(result["metadata"],default=str))
 assert"Joint_parameter_SD"in result["tables"],result["metadata"]
 R=np.asarray(json.loads(raw(name,"R_INFORMATION.json"))["covariance"]);P=result["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float);s=np.sqrt(np.diag(R))
 assert np.max(abs(P-R)/(s[:,None]*s[None,:]))<=.001
 assert result["tables"]["Joint_parameter_SD"].Parametre.iloc[-1]=="rho12"
 for k,a in before.items():np.testing.assert_array_equal(a,out["fit"].model.parameters[k])
 def forbidden(*a,**kw):raise AssertionError("Cached unchanged information must not recompute")
 monkeypatch.setattr(kernel,"hessian",forbidden)
 assert enrich(out,result)["tables"]["Joint_parameter_SD"]is result["tables"]["Joint_parameter_SD"]
 out["coded"]=out["coded"].iloc[:-1]
 assert not{"Joint_parameter_SD","Joint_parameter_covariance"}&enrich(out,result)["tables"].keys()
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

def _mirt_replay(rec,directory,tail,name):
 """Real offline replay with bounded MIRT cost and original numerical checks."""
 import os,subprocess,sys,time
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 manifest=replay_manifest(rec);assert not manifest["unsupported"]
 code=python_code(manifest);assert code is not None
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:z.extractall(directory)
 code=code.replace("results = []","import time\nresults = []")
 code=code.replace('    result = function(*bound.args, **bound.kwargs)',
 '    started = time.perf_counter()\n    print("REPLAY_BEGIN", len(results), call["module"], call["function"], flush=True)\n    result = function(*bound.args, **bound.kwargs)\n    print("REPLAY_END", len(results), time.perf_counter()-started, flush=True)')
 script=directory/"analysis.py";script.write_text(code+"\n"+tail)
 target=Path("validation-output/batch6-software");target.mkdir(parents=True,exist_ok=True)
 (target/f"REPLAY_CALLS_{name}.json").write_text(json.dumps([dict(module=c["module"],function=c["function"])for c in manifest["calls"]]))
 started=time.perf_counter()
 try:
  proc=subprocess.run([sys.executable,str(script)],cwd=directory,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=180)
 except subprocess.TimeoutExpired as e:
  text=e.stdout.decode(errors="replace")if isinstance(e.stdout,bytes)else(e.stdout or"")
  (target/f"REPLAY_TIMING_{name}.txt").write_text("\n".join(l for l in text.splitlines()if l.startswith(("REPLAY_BEGIN","REPLAY_END"))))
  raise
 lines=[l for l in proc.stdout.splitlines()if l.startswith(("REPLAY_BEGIN","REPLAY_END"))]
 (target/f"REPLAY_TIMING_{name}.txt").write_text("\n".join(lines))
 assert proc.returncode==0,proc.stderr
 (target/f"REPLAY_STATUS_{name}.json").write_text(json.dumps(dict(passed=True,seconds=time.perf_counter()-started,call_count=len(manifest["calls"]),item_fit_calls=sum(c["function"]=="fit"for c in manifest["calls"]))))
 return manifest

@pytest.mark.parametrize("name",NAMES)
def test_actual_first_click_all_formats_numerical_replay_and_no_refit(name,tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 import ui.irt_multidim_view as view
 a=json.loads((ROOT/"validation/mirt_cfa_phase1/EVIDENCE.json").read_text())["files"];cfg=json.loads(raw(name,"settings.json"));x=pd.read_csv(io.StringIO(a[name+"/data.csv"]));items=list(x)
 frame=x+1 if name!="NRM"else pd.DataFrame(np.asarray(list("ABCD"))[x.to_numpy(int)],columns=items)
 ids=[f"Batch6P{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids);calls=[];real=view.fit
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(name);return real(*a,**kw)
 monkeypatch.setattr(view,"fit",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=360);page="Çok Boyutlu MTK (MIRT)"
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,is_dichotomous=False,nav_page=page,md_model=name,md_id="PersonID",md_dims=2,md_corr="Yalnız F1–F2",md_quad_2=15,md_iter=cfg["max_iter"],md_tol=cfg["tol"])
 if name=="NRM":state["md_labels"]="A,B,C,D"
 else:state["md_pattern_15_2_False"]={"edited_rows":{7:{"F1":0,"F2":1}},"added_rows":[],"deleted_rows":[]}
 for k,v in state.items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 saved=app.session_state[view.KEY];result=saved["result"]
 Path("validation-output/batch6-software").mkdir(parents=True,exist_ok=True)
 Path(f"validation-output/batch6-software/COLD_{name}.json").write_text(json.dumps(dict(metadata=result["metadata"],fit=saved["outcome"]["fit"].to_dict(include_standard_errors=False),settings=saved["outcome"]["settings"]),default=str))
 assert calls==[name]and"Joint_parameter_SD"in result["tables"],result["metadata"]
 assert result["metadata"]["Inferential_status"]=="WITHHELD"and result["tables"]["EAP"].ID.tolist()==ids
 tab=result["tables"]["Joint_parameter_SD"];cov=result["tables"]["Joint_parameter_covariance"];bundle=saved["bundle"]
 sheet=pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Joint_parameter_SD");np.testing.assert_allclose(sheet["Ortak eğrilik SS"],tab["Ortak eğrilik SS"],atol=1e-12,rtol=0)
 book=pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Joint_parameter_covariance")
 np.testing.assert_allclose(book[list(cov.columns[1:])],cov.iloc[:,1:],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  csv=pd.read_csv(z.open("Joint_parameter_SD.csv"));np.testing.assert_allclose(csv["Ortak eğrilik SS"],tab["Ortak eğrilik SS"],atol=1e-12,rtol=0)
  matrix=pd.read_csv(z.open("Joint_parameter_covariance.csv"));np.testing.assert_allclose(matrix[list(cov.columns[1:])],cov.iloc[:,1:],atol=1e-12,rtol=0)
 word=app.session_state["_academic_history"][page]["docx"];doc=Document(io.BytesIO(word))
 assert any("Ortak eğrilik SS"in[c.text for c in t.rows[0].cells]for t in doc.tables)
 assert {"academic_word","repro_py","repro_zip"}<={b.key for b in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit")==1
 idx=next(i for i in reversed(range(len(names)))if names[i]in("decorate_native","refresh_policy"))
 _mirt_replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+']["tables"]["Joint_parameter_SD"]["Ortak eğrilik SS"].tolist(),open("actual.json","w"))\n',name)
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab["Ortak eğrilik SS"],atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is word
 app.selectbox(key="md_plot_item").select(items[1]).run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is not word
 assert not app.session_state["_repro_pages"][page].errors
