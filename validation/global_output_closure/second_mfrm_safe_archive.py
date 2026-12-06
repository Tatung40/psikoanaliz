"""Aggregate/item+latent-coordinate proof only, never response/person rows."""
import base64,hashlib,json
from pathlib import Path
base=Path("validation-output/master/second_mfrm_archive");records={}
for case in("three_complete","three_missing","four_complete","four_missing"):
 d=base/case;p=json.loads((d/"PYTHON_RAW.json").read_text());r=json.loads((d/"R_ANALYTIC_RAW.json").read_text())
 allowedp=("center","covariance","Hessian","condition","stability","score_per_person","logLik","optimizer_success","optimizer_message","iterations","interior","lower","upper","generation_and_native_CPU","K","N","passed")
 allowedr=("center","R_calibration","R_termination","R_message","R_logLik","covariance","Hessian","SE","condition","stability","score_per_person","R_score_per_person","probability_gap","Jacobian_gap","GH_node_gap","GH_weight_gap","identity_gap","analytic_information_gap","CPU_seconds","previous_R_CPU","passed","gates")
 record=dict(Native={k:p[k]for k in allowedp if k in p},R={k:r[k]for k in allowedr if k in r},comparison=json.loads((d/"COMPARISON.json").read_text()),source_sha256={n:hashlib.sha256((d/n).read_bytes()).hexdigest()for n in("PYTHON_RAW.json","R_ANALYTIC_RAW.json","COMPARISON.json")},no_person_rows=True)
 records[case]=record
 print("SECOND_MFRM_PROFILE_GATES="+json.dumps(dict(case=case,R_gates=r["gates"],R_score=r["R_score_per_person"],Native_score=p["score_per_person"],R_termination=r["R_termination"])),flush=True)
proof=dict(records=records,scope="New GH61 normal MML RSM; all joint facet/step/latent nuisance information; not TAM or interaction inference",source_runs=dict(three_complete=47703082878,three_missing=47703715487,four_complete=47703715487,four_missing=47703715487),item_only=True)
b=json.dumps(proof,indent=2).encode();print("SECOND_MFRM_SAFE_FILE="+json.dumps(dict(name="MASTER_SECOND_MFRM_EVIDENCE.json",sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
