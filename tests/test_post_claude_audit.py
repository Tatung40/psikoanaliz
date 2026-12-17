"""Decisive post-Claude regressions: no calibration, R rerun or Monte Carlo."""
import copy,json,subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.special import expit,logsumexp
from scipy.stats import norm,lognorm,beta
ROOT=Path(__file__).resolve().parents[1]
G=ROOT/"validation/global_output_closure"

def test_partial_4pl_person_output_does_not_borrow_2pl_evidence(monkeypatch):
 import mirt
 from core.irt_masked_univariate import observed_EAP
 def forbidden(*a,**k):raise AssertionError("Unvalidated partial 4PL person scoring")
 monkeypatch.setattr(mirt,"fscores",forbidden)
 x=np.array([[0.,1.],[1.,np.nan],[np.nan,np.nan]])
 out=SimpleNamespace(model="4PL",n_items=2,n_categories=None)
 people=observed_EAP(out,x,["a","b","empty"])
 assert people["Yetenek (θ)"].isna().all()
 assert people["SH (θ)"].isna().all()
 assert people["Belirsizlik türü"].str.contains("WITHHELD").all()
 assert list(people.Birey)==["a","b","empty"]

def test_missing_qualified_block_cannot_pass_evidence_gate(tmp_path,monkeypatch):
 import core.binary_qualified_intervals as B
 B._proof()
 import shutil
 for name in B.ASSETS:
  target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True)
  shutil.copyfile(ROOT/name,target)
 path=tmp_path/B.ASSETS[0];e=json.loads(path.read_text())
 e["cases"]["2PL"]["blocks"].pop("2PL|MAP|item_a")
 path.write_text(json.dumps(e))
 monkeypatch.setattr(B,"ROOT",tmp_path)
 with pytest.raises(ValueError,match="blok"):B._proof()

def test_conditional_policy_keeps_estimands_and_failed_prerequisites_separate():
 d=json.loads((G/"INFERENTIAL_CONDITIONAL_CLOSURE.json").read_text())
 inv=json.loads((G/"MASTER_INVENTORY.json").read_text())
 original={c["cell_id"]:c for c in inv["cells"]if c["after"]=="REQUIRES INFERENTIAL VALIDATION"}
 rows={c["cell_id"]:c for c in d["cells"]}
 assert len(rows)==len(d["cells"])==101 and rows.keys()==original.keys()
 assert Counter(c["category"]for c in rows.values())==d["counts"]==dict(A=3,B=44,C=54)
 assert all(c["stable_cell_id"]==original[k]["stable_cell_id"]for k,c in rows.items())
 assert all(c["inventory_status_unchanged"]=="REQUIRES INFERENTIAL VALIDATION"for c in rows.values())
 for key,c in rows.items():
  if key.startswith(("IRT|RSM|MAP|","IRT|RSM|EAPsum|"))or key=="MIRT|MNRM3D_CFA|ML|partial|item_CI95":assert c["category"]=="C"
 assert not json.loads((G/"MNRM3D_INSTANCE_FAILURE.json").read_text())["passed"]
 assert not json.loads((G/"MAP4PL_FAILURE.json").read_text())["passed"]
 assert not json.loads((G/"MAP4PL_V2_FAILURE.json").read_text())["passed"]

def test_original_inventory_exact_ids_and_only_fifteen_status_promotions():
 baseline=json.loads(subprocess.check_output(["git","show","aaf326e3f6f53f4cbfcde6665f08c78685231292:validation/global_output_closure/MASTER_INVENTORY.json"],cwd=ROOT))
 current=json.loads((G/"MASTER_INVENTORY.json").read_text())
 a={c["cell_id"]:c for c in baseline["cells"]};b={c["cell_id"]:c for c in current["cells"]}
 assert len(a)==len(b)==len(current["cells"])==699 and a.keys()==b.keys()
 assert all(a[k]["stable_cell_id"]==b[k]["stable_cell_id"]for k in a)
 from validation.global_output_closure.map3pl_inventory import TARGETS as M3
 from validation.global_output_closure.map4pl_inventory import TARGETS as M4
 from validation.global_output_closure.link3pl_inventory import TARGETS as L3
 from validation.global_output_closure.nrm_score_inventory import TARGETS as NRM
 score={c["cell_id"] for c in b.values() if c["stable_cell_id"] in NRM.values()}
 assert {k for k in a if a[k]["after"]!=b[k]["after"]}==M3|M4|L3|score
 assert len(M3|M4|L3|score)==15 and len(score)==2
 assert Counter(c["after"]for c in b.values())==current["counts_after"]
 assert current["counts_after"]["AVAILABLE AND VALIDATED"]==310
 assert current["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert [current["counts_after"][k]for k in("REQUIRES NUMERICAL VALIDATION","UNSUPPORTED RUNTIME")]==[2,38]

def differences(fun,v,h=2e-4):
 p=len(v);g=np.empty(p);H=np.empty((p,p));f=fun(v)
 for i in range(p):
  di=np.eye(p)[i]*h;g[i]=(fun(v+di)-fun(v-di))/(2*h)
  H[i,i]=(fun(v+di)-2*f+fun(v-di))/h**2
  for j in range(i):
   dj=np.eye(p)[j]*h
   H[i,j]=H[j,i]=(fun(v+di+dj)-fun(v+di-dj)-fun(v-di+dj)+fun(v-di-dj))/(4*h*h)
 return g,H

@pytest.mark.parametrize("case",["1PL_fixed","1PL_common","2PL"])
@pytest.mark.parametrize("est",["ML","MAP"])
def test_binary_Louis_full_information_against_independent_scalar_derivatives(case,est):
 from core.binary_observed_information import prepare,evaluate,information
 J=3;x=np.array([[0,1,0],[1,0,1],[1,1,0],[0,0,1],[1,np.nan,0],[np.nan,1,1],[0,1,np.nan],[1,0,0]],float)
 v=np.array([-.4,.2,.7])if case=="1PL_fixed"else np.array([1.2,-.4,.2,.7])if case=="1PL_common"else np.array([.8,1.2,1.4,-.4,.2,.7])
 q,w=np.polynomial.hermite.hermgauss(31);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
 def scalar(t):
  a=np.ones(J)if case=="1PL_fixed"else np.repeat(t[0],J)if case=="1PL_common"else t[:J]
  b=t if case=="1PL_fixed"else t[1:]if case=="1PL_common"else t[J:]
  eta=a*(q[:,None]-b);value=0.
  for row in x:
   obs=np.isfinite(row);y=row[obs];z=eta[:,obs]
   value+=logsumexp((-y*np.logaddexp(0,-z)-(1-y)*np.logaddexp(0,z)).sum(1)+np.log(w))
  if est=="MAP":value+=norm.logpdf(b,0,2).sum()if case=="1PL_fixed"else lognorm.logpdf(a,.5,scale=1).sum()
  return value
 ll,lp,g,I,_=evaluate(case,est,v,prepare(x),q,w)
 gn,H=differences(scalar,v)
 assert abs(ll+lp-scalar(v))<1e-10
 np.testing.assert_allclose(g,gn,atol=2e-6,rtol=0)
 np.testing.assert_allclose(I,-H,atol=3e-6,rtol=0)
 assert np.max(abs(I-np.diag(np.diag(I))))>.001
 rec=information(case,est,v,x,q,w)
 assert rec["score_per_person"]>1e-5 and not rec["preflight"]

def test_4pl_Louis_full_information_against_independent_scalar_derivatives():
 from core.map4pl_observed_information import prepare,evaluate
 J=2;x=np.array([[0,0],[0,1],[1,0],[1,1],[1,np.nan],[np.nan,0]],float)
 v=np.array([.9,1.3,-.4,.6,.15,.22,.85,.91])
 q,w=np.polynomial.hermite.hermgauss(31);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
 def scalar(t):
  a,b,c,d=t.reshape(4,J);P=c+(d-c)*expit(a*(q[:,None]-b));value=0.
  for row in x:
   obs=np.isfinite(row);y=row[obs]
   value+=logsumexp((y*np.log(P[:,obs])+(1-y)*np.log1p(-P[:,obs])).sum(1)+np.log(w))
  return value+lognorm.logpdf(a,.5).sum()+norm.logpdf(b,0,2).sum()+beta.logpdf(c,2,8).sum()+beta.logpdf(d,8,2).sum()
 ll,lp,g,I,_=evaluate(v,prepare(x),q,w);gn,H=differences(scalar,v,h=5e-5)
 assert abs(ll+lp-scalar(v))<1e-10
 np.testing.assert_allclose(g,gn,atol=4e-6,rtol=0)
 np.testing.assert_allclose(I,-H,atol=8e-5,rtol=0)
 assert abs(I[0,1])>.001

def test_research_artifacts_exclude_masks_person_rows_and_raw_logs():
 import yaml
 for name in("binwald-pilot","link3pl-instance","map4pl","map4pl-v2","map4pl-v3","mnrm3d-instance"):
  d=yaml.safe_load((ROOT/(".github/workflows/"+name+".yml")).read_text())
  for job in d["jobs"].values():
   for step in job["steps"]:
    if str(step.get("uses","")).startswith("actions/upload-artifact"):
     paths=step["with"]["path"].splitlines()
     assert paths and all(p.strip().endswith(".json")for p in paths)
     assert all(not any(s in p for s in("CONFIG","DIAGNOSTICS","FIT.json",".log","data.csv"))for p in paths)

def test_replay_bundle_contains_each_runtime_source_once():
 import io,zipfile
 from core.reproducible import bundle
 manifest=dict(packages={},calls=[dict(module="core.irt_masked_univariate",function="curvature")])
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,"print('no fit')")))as z:
  names=z.namelist();assert len(names)==len(set(names))
  key="runtime/core/map4pl_observed_information.py"
  assert z.read(key)==(ROOT/"core/map4pl_observed_information.py").read_bytes()
