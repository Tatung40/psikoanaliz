"""Targeted MIRT closure: cached fits, actual R no-fit comparisons, optional one NRM fit."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback,io
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
from mirt.estimation.quadrature import GaussHermiteQuadrature
from validation.mirt_cfa_phase2 import runner as H
from validation.mirt_stage1 import compare as S
from core.irt_mirt_scoring import scoring_fit
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
# Fixed in pre-execution code: float/CSV log-likelihood identity, not an IIF or inferential gate.
LOG_LIKELIHOOD_IDENTITY_ATOL=1e-8
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def put(path,v):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 Path(path).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+"\n")
def rrun(args,out,timeout=600):
 out=Path(out);out.mkdir(exist_ok=True,parents=True)
 with (out/"stdout.log").open("w") as a,(out/"stderr.log").open("w") as b:
  try:
   p=subprocess.run(["Rscript",*map(str,args)],stdout=a,stderr=b,timeout=timeout)
   result=dict(exit_code=p.returncode,status="EXECUTED" if p.returncode==0 else "FAIL")
  except subprocess.TimeoutExpired:result=dict(status="TIMEOUT",seconds=timeout)
 put(out/"execution.json",result)
 if result["status"]!="EXECUTED":raise RuntimeError(str(out)+": "+str(result))
def restore(out):
 a=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())
 for name,text in a["files"].items():
  assert hashlib.sha256(text.encode()).hexdigest()==a["sha256"][name],name
  if name.startswith(("NRM/","M255_2F_GPCM/","datasets/ordinal/")):
   dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(text)
 return a
def configured(f,folder):
 cfg=json.loads((folder/"settings.json").read_text());x=pd.read_csv(folder/"data.csv").to_numpy();ids=pd.read_csv(folder/"ids.csv").ID.tolist()
 return cfg,x,ids
def gpcm(out,a):
 folder=out/"M255_2F_GPCM";cfg=json.loads((folder/"settings.json").read_text())
 # Public archived synthetic ordinal rows, not private original M255 persons.
 x=pd.read_csv(io.StringIO(a["files"]["datasets/ordinal/raw.csv"])).iloc[:,:cfg["k"]].to_numpy(int)-1
 extreme=np.vstack([np.full(cfg["k"],c) for c in range(5)])
 aberrant=np.full((cfg["k"],cfg["k"]),4);np.fill_diagonal(aberrant,0)
 reverse=np.zeros((cfg["k"],cfg["k"]),int);np.fill_diagonal(reverse,4)
 x=np.vstack([x,extreme,aberrant,reverse]);columns=cfg["items"]
 pd.DataFrame(x,columns=columns).to_csv(folder/"data.csv",index=False)
 ids=[f"FIXED-PROBE-{n:04d}" for n in range(len(x))];pd.DataFrame({"ID":ids}).to_csv(folder/"ids.csv",index=False)
 grid=GaussHermiteQuadrature(15,2)
 pd.DataFrame(np.column_stack([grid.nodes,grid.weights]),columns=["F1","F2","weight"]).to_csv(folder/"integration.csv",index=False,float_format="%.17g")
 pd.DataFrame([[a,b] for a in [-2.,-1.,0.,1.,2.] for b in [-2.,-1.,0.,1.,2.]],columns=["F1","F2"]).to_csv(folder/"trace.csv",index=False)
 rrun([HERE/"fixed_evaluate.R",folder,ROOT],folder/"evaluation_logs")
 pars=pd.read_csv(folder/"fit/parameters.csv")
 ra=pars[["a1","a2"]].to_numpy();rd=pars.filter(regex="^d").to_numpy()
 original=FitResult.from_dict(json.loads((folder/"Python/fit.json").read_text()))
 payload=original.to_dict(include_standard_errors=False)
 payload["parameters"]=H.reference_parameter_payload("GPCM",ra,rd)
 rm=json.loads((folder/"fit/metadata.json").read_text());payload["latent_covariance"]=rm["covariance"]
 reference=FitResult.from_dict(payload)
 re=pd.read_csv(folder/"evaluate_saved/eap.csv");sf=scoring_fit(reference)
 e=mirt.fscores(sf,x,method="EAP",n_quadpts=15,person_ids=ids)
 se=mirt.fscores(reference,x,method="EAP",n_quadpts=15,person_ids=ids)
 crit=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
 checks={"fixed_parameter_EAP":H.discrepancy(e.theta,re[["F1","F2"]],crit["calibration_EAP"]),
         "fixed_parameter_SD":H.discrepancy(e.standard_error,re[["SD1","SD2"]],crit["calibration_posterior_SD"])}
 scores=grid.nodes@np.linalg.cholesky(np.asarray(rm["covariance"])).T
 rlog=pd.read_csv(folder/"evaluate_saved/log_likelihood_batch.csv").to_numpy()
 logdelta=np.max(np.abs(sf.model.log_likelihood_batch(x,scores)-rlog))
 # Reuse existing mapping numerical gate; this is conditional arithmetic only.
 checks["log_likelihood_batch"]=H.discrepancy(sf.model.log_likelihood_batch(x,scores),rlog,LOG_LIKELIHOOD_IDENTITY_ATOL)
 checks["probability_identity"]=H.discrepancy(sf.model.probability(scores),reference.model.probability(scores),crit["mapping_probability"])
 assert all(v["status"]=="PASS" for v in checks.values()),checks
 assert ids==re.ID.tolist()
 original_before=json.dumps(original.to_dict(include_standard_errors=False),sort_keys=True)
 own=mirt.fscores(scoring_fit(original),x,method="EAP",n_quadpts=15,person_ids=ids)
 assert original_before==json.dumps(original.to_dict(include_standard_errors=False),sort_keys=True)
 result=dict(status="PASS / FIXED-PARAMETER SCORING ONLY",scope="M255 cached R coefficients on archived synthetic ordinal rows plus25 fixed patterns; NOT original private M255 cohort",
  checks=checks,legacy_EAP_max=float(np.max(np.abs(se.theta-re[["F1","F2"]].to_numpy()))),
  legacy_SD_max=float(np.max(np.abs(se.standard_error-re[["SD1","SD2"]].to_numpy()))),
  cached_python_vs_R_EAP=H.discrepancy(own.theta,re[["F1","F2"]],crit["calibration_EAP"]),
  cached_python_vs_R_SD=H.discrepancy(own.standard_error,re[["SD1","SD2"]],crit["calibration_posterior_SD"]),
  new_calibrations={"Python":0,"R":0},N=len(x),calibration="UNCHANGED native floored likelihood; original real-data calibration evidence remains PARTIAL",
  MAP_TIF_posterior_covariance="MEASURED / NOT CERTIFIED; no new criteria",data_sha256=sha(folder/"data.csv"))
 put(folder/"scoring_comparison.json",result);return result
def nrm(out):
 folder=out/"NRM"
 # Regenerate omitted actual R fixed outputs only: no optimization/new fit.
 for p in ("preflight","fit"):
  src=folder/p
  if src.exists():shutil.move(src,folder/("original_"+p))
 rrun([ROOT/"validation/mirt_cfa_phase1/reference.R",folder,"preflight"],folder/"old_preflight_logs")
 rrun([HERE/"nominal_between.R",folder,"preflight",ROOT],folder/"nominal_preflight_logs")
 # Exactly ONE actual independent R calibration; no retry on failure.
 rrun([HERE/"nominal_between.R",folder,"fit",ROOT],folder/"nominal_fit_logs",600)
 shutil.copytree(folder/"nominal_fit",folder/"fit")
 cfg,x,ids=configured(None,folder)
 f=FitResult.from_dict(json.loads((folder/"Python/fit.json").read_text()))
 # Cached Python fit; derived outputs only, zero calibration.
 H.save_native(folder/"Python",f,x,ids,cfg)
 result=H.compare(folder)
 result["new_calibrations"]={"Python":0,"R":1}
 put(folder/"comparison.json",result);return result
def execute(out,run_nrm):
 assert mirt.__version__=="1.2.0"
 out=Path(out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 a=restore(out);report=dict(status="PARTIAL",versions={"Python":sys.version,"mirt":mirt.__version__,"numpy":np.__version__},
  protocol_sha256=sha(HERE/"PROTOCOL.md"),criteria_sha256=sha(ROOT/"validation/mirt_stage1/criteria.json"),
  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [HERE/"runner.py",HERE/"nominal_between.R",HERE/"fixed_evaluate.R",ROOT/"core/irt_mirt_scoring.py"]},
  execution_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),new_calibrations={"Python":0,"R":0})
 for name,fn in [("MGPCM",lambda:gpcm(out,a)),*([("MNRM",lambda:nrm(out))] if run_nrm else [])]:
  try:report[name]=fn()
  except Exception:report[name]=dict(status="FAIL / PRESERVED",error=traceback.format_exc());put(out/(name+"_failure.json"),report[name])
 report["new_calibrations"]["R"]=int((out/"NRM/nominal_fit/CALIBRATION_ATTEMPTED").exists())
 report["seconds"]=time.monotonic()-start
 report["status"]="PASS / SCOPED NUMERICAL ONLY" if all(report[n]["status"].startswith("PASS") for n in ("MGPCM","MNRM") if n in report) else "PARTIAL / FAILED EVIDENCE PRESERVED"
 put(out/"REPORT.json",report)
 files={}
 for p in sorted(out.rglob("*")):
  if p.is_file() and p.suffix in (".json",".csv",".log",".txt") and p.stat().st_size<4_000_000:
   # Large per-node matrices remain in workflow artifact; summary+fit outputs persist.
   if p.name in ("integration_probabilities.csv","log_likelihood_batch.csv","probabilities.csv","information.csv"):continue
   files[str(p.relative_to(out))]=p.read_text()
 archive=dict(report=report,files=files,sha256={p:hashlib.sha256(t.encode()).hexdigest() for p,t in files.items()})
 put(out/"EVIDENCE.json",archive);print(json.dumps(report,default=str))
 return 0 if report["MGPCM"]["status"].startswith("PASS") else 1
def audit(path):
    document=json.loads(Path(path).read_text())
    a=document.get("primary",document)
    def verified(block):
        for name,value in block["files"].items():
            assert hashlib.sha256(value.encode()).hexdigest()==block["sha256"][name],name
    verified(a)
    assert a["report"]["protocol_sha256"]==sha(HERE/"PROTOCOL.md")
    criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
    assert a["report"]["criteria_sha256"]==sha(ROOT/"validation/mirt_stage1/criteria.json")
    assert a["report"]["source_sha256"]["core/irt_mirt_scoring.py"]==sha(ROOT/"core/irt_mirt_scoring.py")
    g=a["report"]["MGPCM"];assert g["status"]=="PASS / FIXED-PARAMETER SCORING ONLY"
    for name,key in (("fixed_parameter_EAP","calibration_EAP"),("fixed_parameter_SD","calibration_posterior_SD"),("probability_identity","mapping_probability")):
        c=g["checks"][name];assert c["status"]=="PASS" and c["tolerance"]==criteria[key] and 0<=c["max_absolute"]<=criteria[key]
    # Engineering log-likelihood identity1e-8 was fixed in pre-execution code;
    # it is NOT an information-function or inferential certification threshold.
    ll=g["checks"]["log_likelihood_batch"]
    assert ll["tolerance"]==1e-8 and 0<=ll["max_absolute"]<=1e-8
    if "efa" in document:
        verified(document["efa"])
        old=document["efa"]["report"];assert old["status"]=="FAIL"
        c=old["checks"]["probability"];assert c["status"]=="FAIL" and c["tolerance"]==criteria["calibration_probability"] and c["max_absolute"]>c["tolerance"]
    if "efa_precision" in document:
        block=document["efa_precision"];verified(block);r=block["report"]
        assert block["execution"]["protocol_sha256"]==sha(HERE/"EFA_PRECISION_AMENDMENT.md")
        assert r["status"]=="PASS / SCOPED NUMERICAL ONLY" and r["Python"]["converged"] is True and r["R"]["converged"] is True
        assert r["R"]["version"]=="1.48" and r["constraints"]=={"Python":True,"R":True}
        assert r["parameter_count"]=={"Python":89,"R":89,"expected":89,"valid":True}
        mapping={"probability":"calibration_probability","IIF":"calibration_information","EAP":"calibration_EAP","SD":"calibration_posterior_SD","covariance":"calibration_covariance","common_logLik":"common_logLik","Python_native_LL":"native_common_logLik","R_native_LL":"native_common_logLik","prior_mass":"mapping_prior_mass","slopes":"calibration_parameters","adjacent_intercepts":"calibration_parameters","centered_steps":"calibration_parameters","same_parameter_EAP":"calibration_EAP","same_parameter_SD":"calibration_posterior_SD"}
        for name,key in mapping.items():
            c=r["checks"][name];assert c["status"]=="PASS" and c["tolerance"]==criteria[key] and 0<=c["max_absolute"]<=criteria[key],name
        for name in ("MAP","TIF","posterior_covariance"):
            assert r["checks"][name]["status"]=="MEASURED / NOT CERTIFIED" and r["checks"][name]["tolerance"] is None
    if "nrm_ramsay" in document:
        verified(document["nrm_ramsay"])
        nr=document["nrm_ramsay"]["report"]
        assert nr["protocol_sha256"]==sha(HERE/"NRM_ACCELERATION_AMENDMENT.md")
        assert nr["Python_calibrations"]==0 and nr["R_calibration_attempts"]<=1
        if nr["status"].startswith("PASS"):
            cr=nr["comparison"]
            assert cr["Python"]["converged"] is True and cr["R"]["converged"] is True and cr["R"]["constraints_valid"] is True
            assert all(v["status"] in ("PASS","MEASURED / NOT CERTIFIED") for v in cr["checks"].values())
    return {"integrity":"PASS","new_calibrations":0,"scoring":g["status"],
       "EFA_default":"FAIL / PRESERVED","EFA_precision":document.get("efa_precision",{}).get("report",{}).get("status","NOT EXECUTED"),
       "MNRM":document.get("nrm_ramsay",{}).get("report",{}).get("status",a["report"]["MNRM"]["status"])}
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--execute",type=Path);p.add_argument("--nrm",action="store_true");p.add_argument("--audit",type=Path);a=p.parse_args()
 if a.execute:sys.exit(execute(a.execute,a.nrm))
 if a.audit:print(json.dumps(audit(a.audit)))
