"""Actual full ML item/link proofs, never response/person data."""
import base64,hashlib,json
from pathlib import Path
import pandas as pd
root=Path("validation-output/master/second_poly_archive")
for model in("GRM","GPCM"):
 d=root/model;comparison=json.loads((d/"COMPARISON.json").read_text());assert comparison["passed"];forms={}
 for form in("X","Y"):
  q=d/form;fit=json.loads((q/"ITEM_FIT.json").read_text());n=json.loads((q/"Python_INFORMATION.json").read_text());r=json.loads((q/"R_FIXED_INFORMATION.json").read_text());x=pd.read_csv(q/"data.csv")
  fields=("model","log_likelihood","aic","bic","n_parameters","n_observations","converged","n_iterations","parameters")
  packet=dict(schema="psikoanaliz-full-ML-form-1",model=model,N=500,J=8,n_categories=4,items=list(x),center=n["center"],covariance=n["covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61),score_per_person=n["score_per_person"],condition=n["condition"],stability=n["information_stability"],response_sha256=hashlib.sha256(x.to_numpy(float).tobytes()).hexdigest(),status="LIMITED numerical full observed ML covariance; no CI coverage")
  forms[form]=dict(fit={k:fit[k]for k in fields},packet=packet,R=r,Native_preflight=n["preflight"],source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in(q/"ITEM_FIT.json",q/"Python_INFORMATION.json",q/"R_FIXED_INFORMATION.json",q/"data.csv")})
 r=json.loads((d/"R_CURVE_RAW.json").read_text());n=json.loads((d/"PYTHON_CURVE_RAW.json").read_text())
 proof=dict(passed=True,source_run=47704138061,forms=forms,R_methods=r["methods"],Native_methods=n["methods"],comparison=comparison,independent_public_cohorts=True,no_person_or_response_rows=True,new_R_calibrations=0,no_CI_SEE_claim=True)
 b=json.dumps(proof,indent=2).encode();print("SECOND_POLY_SAFE_FILE="+json.dumps(dict(name="MASTER_SECOND_"+model+"_LINK_EVIDENCE.json",sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
