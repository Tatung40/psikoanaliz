"""Actual evidence-gated historical transitions; separate refined scopes, no denominator inflation."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
FIELDS=("module","model","estimator","data_condition","output")
def read(n):return json.loads((HERE/n).read_text())
def identity(c):return "|".join(str(c[k])for k in FIELDS)
def build():
 old=json.loads((ROOT/"validation/mega_scientific_closure_iii/INVENTORY.json").read_text());assert len(old["cells"])==699
 prod=read("MASTER_PRODUCTION_EVIDENCE.json");assert all(x["tests"]>0 for x in prod["targets"].values())
 rsm=read("MASTER_RSM_EVIDENCE.json")["report"];assert rsm["passed"]and rsm["masks"]==254 and rsm["mathematical_total_rows"]==3302
 wle=read("MASTER_WLE_EVIDENCE.json")["report"]["cases"]["M255_native_complete"];assert wle["passed"]and all(wle["gates"].values())
 roots=read("MASTER_CANONICAL_ROOT_EVIDENCE.json")["report"]["cases"];assert all(p["passed"]and p["rows"]==32 and all(p["gates"].values())for p in roots.values())
 gt=read("MASTER_GT_BOUNDARY_EVIDENCE.json")["report"]["cases"];assert all(x["passed"]and all(x["gates"].values())for x in gt.values())
 pcm=read("MASTER_PCM_LINK_EVIDENCE.json");assert pcm["passed"]and pcm["form_comparison"]["passed"]and pcm["link_comparison"]["passed"]
 cells=[];changes=[]
 for original in old["cells"]:
  c=dict(original);c["before"]=c["after"];human=identity(c);c["cell_id"]=human;c["stable_cell_id"]="h699:"+hashlib.sha256(human.encode()).hexdigest()[:20]
  reason=scope=evidence=None
  if c["module"]=="IRT"and c["model"]=="RSM"and c["estimator"]=="EAPsum"and c["data_condition"].endswith("/partial_observed")and c["output"]in("score_posterior_mean","score_posterior_SD"):
   assert c["before"]=="UNSUPPORTED RUNTIME";evidence="MASTER_RSM_EVIDENCE.json";reason="Actual independent R observed-total convolution and genuine production/replay passed."
   scope="Exact frozen J8/C4 RSM point and sigma; all254 nonempty proper observed masks; no pattern-EAP substitution, blank persons refused."
  if c["module"]=="MIRT"and c["model"]in("M255_fixed_GPCM2D","EFA_fixed_GPCM2D")and c["estimator"]=="WLE"and c["data_condition"]in("existing32_complete","partial_observed")and c["output"]in("theta_vector","weighted_curvature_SD_vector","weighted_curvature_covariance"):
   assert c["before"]=="REQUIRES NUMERICAL VALIDATION";evidence="MASTER_WLE_EVIDENCE.json"if c["model"].startswith("M255")and c["data_condition"]=="existing32_complete"else"MASTER_CANONICAL_ROOT_EVIDENCE.json";reason="Exact determinant-WLE at archived Native item point independently matched R with all-row solver/KKT/curvature gates; genuine exports/replay."
   scope="Fixed M255 J10 or EFA J15 Native GPCM2D coefficients/covariance; complete or exactly registered observed masks (M255 missing0,5; EFA missing0,1,2). Weighted-objective curvature, NOT Fisher SE or confidence coverage. Unsupported masks/blank refused."
  if c["module"]=="GTheory"and c["model"]=="p x (i:r)"and c["estimator"]=="REML"and c["before"]=="NOT APPLICABLE":
   assert c["data_condition"]in("original_balanced","original_missing_cells")and c["output"]in("rho_squared","phi_squared","universe_variance","relative_error_variance","absolute_error_variance","relative_SEM","absolute_SEM")
   evidence="MASTER_GT_BOUNDARY_EVIDENCE.json";reason="Explicit correction of prior NA classification: identifiable projected covariance kernels, constrained KKT and free Hessian at original lme4 boundary point; old convergence flags unchanged."
   scope="Original P8/R3/I4-within-R, N96 or93, exactly one zero p:r component. Point G/Phi/SEM/D only; no variance SE/profile interval or repeated-sampling certificate."
  if human=="Equating|PCM|A=1_mean_shift|matched_anchor_complete|link_SE_B":
   assert c["before"]=="REQUIRES NUMERICAL VALIDATION";evidence="MASTER_PCM_LINK_EVIDENCE.json";reason="Full form-specific24-coordinate ML covariance, independent public cohorts and exact unrounded R/plink location functional passed; production/replay."
   scope="Two complete PCM N500/J8/C4, ML/N01/GH61/max1000/tol1e-8, all8 matched anchors, explicit independent cohorts; A1 fixed; no MAP/diagonal/CI substitution."
  if reason:
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason=reason,evidence="validation/global_output_closure/"+evidence,availability_scope=scope,validation_layer="numerical_limited")
   changes.append({k:c[k]for k in("cell_id","stable_cell_id","before","after","availability_scope","evidence","reason")})
  cells.append(c)
 assert len({identity(c)for c in cells})==len({c["stable_cell_id"]for c in cells})==699
 assert len(changes)==29 and Counter(c["before"]for c in changes)=={"REQUIRES NUMERICAL VALIDATION":13,"UNSUPPORTED RUNTIME":2,"NOT APPLICABLE":14}
 before=dict(Counter(c["before"]for c in cells));after=dict(Counter(c["after"]for c in cells))
 assert after["AVAILABLE AND VALIDATED"]==310 and after["REQUIRES INFERENTIAL VALIDATION"]==101 and after["METHODOLOGICALLY UNDEFINED"]==13
 assert all(c["after"]==c["before"]for c in cells if c["before"]in("AVAILABLE AND VALIDATED","REQUIRES INFERENTIAL VALIDATION","METHODOLOGICALLY UNDEFINED"))
 result=dict(schema="master-historical699-v1",baseline="166873ab36dac123c62d9993dc75dd216d3d1f93",platform_exhaustive=False,total_cells=699,counts_before=before,counts_after=after,changed_to_limited=len(changes),numerical_recoveries=13,runtime_recoveries=2,classification_corrections=14,inferential_promotions=0,scoped_avoidable_marked_cells=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_count=None,cells=cells,rule="GT NA correction explicit; no historical TAM/EG-inference promotion. No projected cells.")
 expanded=[]
 def add(key,numerical,inferential,scope,evidence,parent=None):
  expanded.append(dict(cell_id="expanded|"+key,stable_cell_id="expanded:"+hashlib.sha256(key.encode()).hexdigest()[:20],numerical_status=numerical,inferential_status=inferential,production_status="TARGETED ACCEPTANCE PASS",scope=scope,evidence=evidence,historical_parent=parent,relation="separate exact scoped qualification; not historical parent closure"if parent else"existing output omitted from historical699"))
 eg=read("MASTER_EG_COVERAGE_EVIDENCE.json");assert eg["passed"]and eg["dataset_pairs"]==17200 and len(eg["cells"])==4
 for d in eg["cells"]:
  assert all(e["passed"]for e in d["endpoints"])
  add("Equating|EG_linear|"+d["fixture"]+"|N"+str(d["N"])+"|pointwise_CI95","INDEPENDENT R SEE PASS","PREREGISTERED DATASET-CLUSTER GATES PASS","Exact two declared public discrete populations, independent equal-N"+str(d["N"])+"cohorts, 21scorepoints, no bandwidth/smoothing; no unknown-DGP generalization.","MASTER_EG_COVERAGE_EVIDENCE.json","Equating|observed_score|EG_linear|registered_frequency_input|equated_score_CI95")
 add("CTT|raw_score_omega","ARCHIVED INDEPENDENT R NUMERICAL PASS","NOT NEWLY CERTIFIED","Same existing FA fit, loadings/residuals transformed back by actual item SD; no extra fit.","MASTER_CTT_R_REFERENCE.json")
 add("CTT|Feldt_alpha_CI_formula","54ACTUAL psych alpha.ci ENDPOINTS PASS","Parallel-normal analytical assumptions; no general-population coverage certificate","Correct F df1=N-1/df2=(N-1)(k-1) order; old positivealpha/N gates and UI clipping preserved.","MASTER_FELDT_EVIDENCE.json")
 m=read("MASTER_MFRM_ARCHIVED_EVIDENCE.json")["proof"];assert m["COMPARISON.json"]["information_passed"]and m["COMPARISON.json"]["conditional_scores_passed"]
 for output in ("item_and_facet_parameters","joint_parameter_covariance","person_EAP","person_posterior_SD","person_WLE","person_WLE_SE","logLik","category_probabilities"):
  parent="MFRM|TAM_four_facet_RSM|MML|connected_complete|"+output
  add("MFRM|archived_mfrmr_four_facet_GH61|complete|"+output,"LIMITED numerical independent fixed-point evidence","WITHHELD","Exact public complete archived mfrmr0.2.4 point; free latent mean/variance, full10joint nuisance covariance,73mathematical totals; opt-in existing-point postprocess, NOT new calibration or TAM-compatible.", "MASTER_MFRM_ARCHIVED_EVIDENCE.json",parent)
 extra=dict(schema="master-expanded-qualified-scopes-v1",platform_exhaustive=False,historical_denominator=699,qualified_scope_records=len(expanded),independent_output_total=None,no_double_count_rule="Expanded scoped qualifications/parent links are not summed with historical anchors as a platform output total. Source candidates are separate, unreviewed, not recovered cells.",records=expanded,source_census="MASTER_PLATFORM_SOURCE_INVENTORY.json.gz",semantic_review_complete=False)
 return result,changes,extra
if __name__=="__main__":
 d,changes,expanded=build()
 for name,value in(("MASTER_INVENTORY.json",d),("MASTER_RECOVERED_CELLS.json",changes),("MASTER_EXPANDED_INVENTORY.json",expanded)):
  (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as file:
  writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));writer.writeheader();writer.writerows(d["cells"])
 print("MASTER_ACTUAL_INVENTORY="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
 print("MASTER_ACTUAL_EXPANDED="+json.dumps({k:v for k,v in expanded.items()if k!="records"}))
