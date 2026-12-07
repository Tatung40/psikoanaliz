"""Offline allowlisted item/scalar archival, not a numerical re-execution."""
import base64,hashlib,json
from pathlib import Path
root=Path("validation-output/master/completed");out=root/"safe";out.mkdir(parents=True,exist_ok=True)
pcm=root/"pcm";feldt=root/"feldt"
def read(p):return json.loads(p.read_text())
fc=read(pcm/"FORM_COMPARISON.json");lc=read(pcm/"LINK_COMPARISON.json");rm=read(pcm/"R_MEAN_RAW.json");nd=read(pcm/"NATIVE_DIAGNOSTICS.json")
assert fc["passed"]and lc["passed"]and rm["passed"]
forms={};timings={}
safe_fit={"model","log_likelihood","aic","bic","n_parameters","n_observations","converged","n_iterations","parameters","latent_covariance","latent_mean"}
for form in("X","Y"):
 d=pcm/form;p=read(d/"Python_INFORMATION.json");r=read(d/"R_INFORMATION.json");fit=read(d/"ITEM_FIT.json")
 assert p["preflight"]and r["passed"]
 forms[form]=dict(center=p["center"],Native_covariance=p["covariance"],R_covariance=r["covariance"],R_SE=r["SE"],R_condition=r["condition"],R_stability=r["stability"],R_score=r["score"],R_center_gap=r["center_gap"],R_center_drift=r["center_drift"],R_Jacobian_gap=r["Jacobian_gap"],Native_score=p["score_per_person"],Native_condition=p["condition"],Native_stability=p["information_stability"])
 timings[form]=read(d/"R_PROCESS_TIMING.json")
 (out/("MASTER_PCM_"+form+"_ITEM_POINT.json")).write_text(json.dumps(dict(source_run=47639444985,fit={k:v for k,v in fit.items()if k in safe_fit},no_person_or_response_rows=True),indent=2))
proof=dict(passed=True,form_comparison=fc,link_comparison=lc,R_mean_reference=rm,forms=forms,Native_diagnostics=nd,R_timings=timings,source_run=47639444985,artifacts=[15983905167,15983297874,15983472349,15983557011],full_joint_ML=True,independent_cohorts=True,parameter_order="item-major steps b1,b2,b3; all24 free; N01 identification",model="PCM",settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61),N=500,J=8,C=4,no_MAP=True,no_diagonal_substitute=True,no_coverage_claim=True,no_person_or_response_rows=True)
(out/"MASTER_PCM_LINK_EVIDENCE.json").write_text(json.dumps(proof,indent=2))
raw=(feldt/"R_RAW.json").read_bytes();d=json.loads(raw);assert len(d["rows"])==54
(out/"MASTER_FELDT_R_RAW.json").write_bytes(raw)
cost=dict(PCM_Native=nd["CPU_seconds"],PCM_R_information=sum(v["CPU_seconds"]for v in timings.values()),PCM_R_mean=rm["CPU_seconds"],Feldt_R=d["CPU_seconds"],recovery_scientific_computations=0,Rreruns=0,newcalibrations=0)
(out/"MASTER_RECOVERED_TIMINGS.json").write_text(json.dumps(cost,indent=2));print("MASTER_COMPLETED_COSTS="+json.dumps(cost))
for p in sorted(out.iterdir()):
 raw=p.read_bytes();b=base64.b64encode(raw).decode()
 for i in range(0,len(b),10000):print("MASTER_COMPLETED_CHUNK="+json.dumps(dict(path=p.name,index=i//10000,sha256=hashlib.sha256(raw).hexdigest(),data=b[i:i+10000])))
