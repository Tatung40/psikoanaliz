"""Evidence-gated second tranche; old master_final_inventory remains a frozen stage."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from validation.global_output_closure.master_final_inventory import build as prior_build,identity
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
LIMITED="AVAILABLE WITH LIMITED EVIDENCE";NUM="REQUIRES NUMERICAL VALIDATION";RUN="UNSUPPORTED RUNTIME"
def read(n):return json.loads((HERE/n).read_text())
def passed(p):
 assert p["passed"] is True
 if "gates"in p:assert all(v is True for v in p["gates"].values())
def build():
 d,old_changes,expanded=prior_build()
 before=dict(d["counts_after"]);assert before[LIMITED]==167 and before[NUM]==48 and before[RUN]==52
 prod=read("MASTER_PRODUCTION_EVIDENCE.json")["new_tranche_targets"]
 for key in ("PCM_HB_SL","NRM_weighted_total","GRM_GPCM_full_ML_link","MFRM_normal_MML"):
  assert prod[key]["passed"] and prod[key]["tests"]>0
 expected={}
 for model in ("GRM","GPCM"):
  p=read("MASTER_SECOND_"+model+"_LINK_EVIDENCE.json");passed(p);passed(p["comparison"])
  assert p["independent_public_cohorts"] and p["no_CI_SEE_claim"]
  for method,short in (("Haebara","HB"),("Stocking-Lord","SL")):
   passed(p["comparison"]["methods"][short])
   for output in ("link_SE_A","link_SE_B","link_covariance_AB"):
    expected["|".join(("Equating",model,method,"matched_anchor_complete",output))]=(NUM,"MASTER_SECOND_"+model+"_LINK_EVIDENCE.json","Two complete independent public ML forms N500/J8/C4; N01/GH61/max1000/tol1e-8; all8 matched anchors; full32-coordinate sampling covariance per form; no MAP, SEE or CI claim.")
 n=read("MASTER_SECOND_NRM_TOTAL_EVIDENCE.json");passed(n);passed(n["comparison"])
 assert n["comparison"]["masks"]==255 and n["comparison"]["score_totals"]==4343
 for condition in ("complete_nominal","partial_nominal"):
  for output in ("theta","posterior_SD"):
   expected["|".join(("IRT","NRM","EAPsum_with_explicit_score_weights",condition,output))]=(RUN,"MASTER_SECOND_NRM_TOTAL_EVIDENCE.json","Exact archived ML N500/J8/C4 point and N01 prior; explicit per-item permutation of score weights [0,1,3,4]; exact observed-total convolution, all255 nonempty masks. Conditional posterior, not pattern EAP, sampling SE or CI. Blank persons refused.")
 changes=[]
 for c in d["cells"]:
  c["before_second_tranche"]=c["after"]
  if c["cell_id"]not in expected:continue
  previous,evidence,scope=expected[c["cell_id"]];assert c["after"]==previous
  c.update(after=LIMITED,availability_scope=scope,evidence="validation/global_output_closure/"+evidence,reason="Independent matched R reference and genuine production/export/fresh-process replay PASS.",validation_layer="numerical_limited")
  changes.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],before=previous,after=LIMITED,evidence=c["evidence"],availability_scope=scope))
 assert len(changes)==len(expected)==16 and Counter(c["before"]for c in changes)=={NUM:12,RUN:4}
 d.update(schema="master-historical699-v2",counts_before_second_tranche=before,counts_after=dict(Counter(c["after"]for c in d["cells"])),changed_to_limited=len(old_changes)+16,numerical_recoveries=25,runtime_recoveries=6,classification_corrections=14,inferential_promotions=0,second_tranche=dict(numerical=12,runtime=4,inferential=0))
 assert d["counts_after"]=={"AVAILABLE AND VALIDATED":310,LIMITED:183,NUM:36,"REQUIRES INFERENTIAL VALIDATION":101,RUN:48,"METHODOLOGICALLY UNDEFINED":13,"NOT APPLICABLE":8}
 assert len({c["stable_cell_id"]for c in d["cells"]})==699 and len(d["cells"])==699
 for c in d["cells"]:
  if c["before_second_tranche"]not in(NUM,RUN):assert c["after"]==c["before_second_tranche"]
  if c["module"]=="MFRM":assert c["after"]==c["before_second_tranche"]
 def add(key,scope,evidence,parent=None):
  expanded["records"].append(dict(cell_id="expanded|"+key,stable_cell_id="expanded:"+hashlib.sha256(key.encode()).hexdigest()[:20],numerical_status="AVAILABLE WITH LIMITED EVIDENCE",inferential_status="NOT NEWLY CERTIFIED",production_status="TARGETED ACCEPTANCE PASS",scope=scope,evidence=evidence,historical_parent=parent,relation="alternative engine/profile qualification; NOT historical parent closure"if parent else"separate exact qualified scope; not an additive platform total"))
 pcm=read("MASTER_SECOND_PCM_CURVE_EVIDENCE.json");passed(pcm);passed(pcm["comparison"])
 for method,short in (("Haebara","HB"),("Stocking-Lord","SL")):
  passed(pcm["comparison"]["methods"][short])
  for output in ("link_SE_A","link_SE_B","link_covariance_AB"):
   add("Equating|PCM_calibrated_forms_free_A_curve|"+method+"|"+output,"Same independent public PCM N500/J8/C4 ML forms; free A curve alignment transforms slopes to1/A (GPCM representation), NOT PCM/Rasch-preserving fixed-A1 linking; full48-coordinate covariance; no SEE/CI.","MASTER_SECOND_PCM_CURVE_EVIDENCE.json")
 m=read("MASTER_SECOND_MFRM_EVIDENCE.json");s=read("MASTER_SECOND_MFRM_SCORING_EVIDENCE.json");passed(s["comparison"])
 newton=read("MASTER_SECOND_MFRM_BOUNDED_NEWTON_EVIDENCE.json");passed(newton["proof"])
 for profile in ("three_complete","three_missing","four_complete","four_missing"):
  comparison=m["records"][profile]["comparison"]
  if profile=="three_missing":
   assert not comparison["passed"] and comparison["gates"]["SE"] and comparison["gates"]["stdcov"]
   assert newton["proof"]["initial_R_nlminb_termination"]==1
  else:passed(comparison)
  passed(s["comparison"]["profiles"][profile])
  for output in ("item_and_facet_parameters","joint_parameter_covariance","person_EAP","person_posterior_SD","person_WLE","person_WLE_SE","logLik","category_probabilities"):
   parent="MFRM|TAM_four_facet_RSM|MML|connected_"+("missing_cells"if profile.endswith("missing")else"complete")+"|"+output if profile.startswith("four")else None
   add("MFRM|native_normal_GH_MML|"+profile+"|"+output,"Optional native normal GH61 MML; sum-zero facets and common steps, free latent mean/variance, full joint nuisance covariance; C4, connected identifiable 3/4-facet registered small-fixture mechanism. Actual runtime KKT/PD/conditioning/stability mandatory; person posterior and Warm expected-Fisher SE conditional on fitted facets. NOT TAM quadrature equivalence, interaction or sampling-coverage certification.","MASTER_SECOND_MFRM_EVIDENCE.json;MASTER_SECOND_MFRM_BOUNDED_NEWTON_EVIDENCE.json;MASTER_SECOND_MFRM_SCORING_EVIDENCE.json",parent)
 expanded.update(schema="master-expanded-qualified-scopes-v2",qualified_scope_records=len(expanded["records"]),new_second_tranche_qualifications=38,independent_output_total=None,semantic_review_complete=False)
 assert len(expanded["records"])==52 and len({r["stable_cell_id"]for r in expanded["records"]})==52
 assert all(not r.get("historical_parent")or r["historical_parent"]in {c["cell_id"]for c in d["cells"]}for r in expanded["records"])
 return d,old_changes+changes,expanded,changes
if __name__=="__main__":
 d,all_changes,expanded,new=build()
 for name,value in (("MASTER_INVENTORY.json",d),("MASTER_RECOVERED_CELLS.json",all_changes),("MASTER_EXPANDED_INVENTORY.json",expanded),("MASTER_SECOND_RECOVERED_CELLS.json",new)):
  (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));writer.writeheader();writer.writerows(d["cells"])
 print("SECOND_ACTUAL_COUNTS="+json.dumps(dict(before=d["counts_before_second_tranche"],after=d["counts_after"],new_historical=len(new),expanded=expanded["qualified_scope_records"])),flush=True)
