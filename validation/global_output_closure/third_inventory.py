"""Third tranche only: exact R/prod evidence; frozen earlier-stage builders unchanged."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from validation.global_output_closure.master_second_inventory import build as previous
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
LIMITED="AVAILABLE WITH LIMITED EVIDENCE";NUM="REQUIRES NUMERICAL VALIDATION"
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,old,expanded,_=previous();before=dict(d["counts_after"]);assert before[LIMITED]==183 and before[NUM]==36
 proof=read("MASTER_THIRD_ZSTD_EVIDENCE.json");prod=read("MASTER_THIRD_ZSTD_PRODUCTION_EVIDENCE.json");native=read("MASTER_THIRD_NATIVE_ZSTD_PRODUCTION_EVIDENCE.json")
 assert proof["passed"]and all(proof["gates"].values())and proof["groups"]==30 and proof["max_absolute_difference"]<=1e-8
 assert prod["passed"]and prod["tests"]==5 and native["passed"]and native["tests"]==1
 raw=(ROOT/"core/mfrm_residual_standardization.py").read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==proof["kernel_git_blob_sha1"]
 expected={}
 for condition in("connected_complete","connected_missing_cells"):
  for output in("infit_ZSTD","outfit_ZSTD"):
   expected["|".join(("MFRM","TAM_three_facet_RSM","MML",condition,output))]=dict(evidence="MASTER_THIRD_ZSTD_EVIDENCE.json",scope="Given finite EAP measures: C4 additive RSM conditional residual cube-root ZSTD, matched actual sirt4.2-133::pcm.fit. Missing responses excluded; |adjusted theta|<=12 and |step|<=6, positive moment variances. Estimated measures/repeated ratings do NOT have certified standard-normal/p/CI/coverage validity.")
 production=read("MASTER_THIRD_UNIFORM_PRODUCTION_EVIDENCE.json")
 assert production["passed"]and production["tests"]==5 and production["software"][0]["primary_fit_calls"]==2
 from core.mfrm_native_uniform import _proof
 for profile,condition in(("complete","connected_complete"),("missing","connected_missing_cells")):
  p=_proof(profile);assert p["person_comparison"]["N"]==250 and p["person_comparison"]["masks"]==(1 if profile=="complete"else 5)
  assert p["comparison"]["passed"]and p["comparison"]["max_stdcov"]<=.001
  scope="Explicit opt-in Native joint ML at actual documented TAM fixed61 theta[-6,6], width.2*normal-density likelihood; N250/item4/rater3/task2/C4, sum-zero facets/common steps, free mean/variance, complete or registered5 connected missing masks (19–20/24 contexts). Full10-coordinate nuisance covariance; runtime convergence/KKT/PD/condition/stability required. Default TAM and failed EM attempts unchanged. Person EAP/SD and Warm expected-Fisher SE conditional on fitted facets; no sampling coverage/CI/p/MAR/MNAR certification."
  for output in("item_and_facet_parameters","joint_parameter_covariance","person_EAP","person_posterior_SD","person_WLE","person_WLE_SE","logLik","category_probabilities"):
   expected["|".join(("MFRM","TAM_four_facet_RSM","MML",condition,output))]=dict(evidence="MASTER_THIRD_MFRM_"+profile.upper()+"_PROOF.json",scope=scope)
 interaction_prod=read("MASTER_THIRD_INTERACTION_PRODUCTION_EVIDENCE.json")
 assert interaction_prod["passed"]and interaction_prod["tests"]==5 and interaction_prod["software"][0]["primary_fit_calls"]==4
 from core.mfrm_interaction_joint import _proof as interaction_proof
 for profile,condition in(("complete","connected_complete"),("missing","connected_missing_cells")):
  p=interaction_proof(profile)
  assert p["comparison"]["LR_gap"]<=1e-5 and p["comparison"]["gamma_parameter_gap"]<=1e-4
  for output in("interaction_LR","interaction_coefficients","interaction_SE"):
   expected["|".join(("MFRM","TAM_three_facet_RSM","MML",condition,output))]=dict(evidence="MASTER_THIRD_INTERACTION_"+profile.upper()+"_PROOF.json",scope="Explicit opt-in same documented TAM MML finite61 density target; N300/item4/rater3/C4 complete or registered5 connected missing masks. Exact actual TAM item/rater/step/row-column-zero interaction constraints; base9/full15 free coordinates including latent mean/variance and all nuisance cross blocks. Actual runtime convergence/KKT/PD/conditioning/stability. Coefficients/SS and LR statistic only; df6 is model-rank difference, not a chi-square p/CI/coverage certificate. Prior failed TAM/mfrmr fits remain failed; defaults unchanged.")
 changes=[]
 for c in d["cells"]:
  c["before_third_tranche"]=c["after"]
  if c["cell_id"]not in expected:continue
  assert c["after"]==NUM;e=expected[c["cell_id"]]
  c.update(after=LIMITED,evidence="validation/global_output_closure/"+e["evidence"],availability_scope=e["scope"],reason="Matched actual R reference plus production/export/numeric fresh-process replay PASS; historical negatives retained.",validation_layer="numerical_limited")
  changes.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],before=NUM,after=LIMITED,evidence=c["evidence"],availability_scope=e["scope"]))
 assert len(changes)==len(expected)==26 and len(d["cells"])==len({c["stable_cell_id"]for c in d["cells"]})==699
 d.update(schema="master-historical699-v3",counts_before_third_tranche=before,counts_after=dict(Counter(c["after"]for c in d["cells"])),third_tranche=dict(numerical=26,runtime=0,inferential=0),changed_to_limited=len(old)+26,numerical_recoveries=d["numerical_recoveries"]+26)
 assert d["counts_after"]=={"AVAILABLE AND VALIDATED":310,LIMITED:209,NUM:10,"REQUIRES INFERENTIAL VALIDATION":101,"UNSUPPORTED RUNTIME":48,"METHODOLOGICALLY UNDEFINED":13,"NOT APPLICABLE":8}
 for c in d["cells"]:
  if c["cell_id"]not in expected:assert c["after"]==c["before_third_tranche"]
 assert expanded["qualified_scope_records"]==52 and not d["platform_exhaustive"]and d["global_avoidable_count"]is None
 return d,old+changes,expanded,changes
if __name__=="__main__":
 d,all_changes,expanded,new=build()
 for n,v in(("MASTER_INVENTORY.json",d),("MASTER_RECOVERED_CELLS.json",all_changes),("MASTER_EXPANDED_INVENTORY.json",expanded),("MASTER_THIRD_RECOVERED_CELLS.json",new)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("THIRD_ACTUAL_COUNTS="+json.dumps(dict(before=d["counts_before_third_tranche"],after=d["counts_after"],new_historical=len(new),expanded_qualified_scopes=expanded["qualified_scope_records"],expanded_is_additive=False)),flush=True)
