"""Reuse the historical699 cells; advance only executed reference and production gates."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIELDS=("module","model","estimator","data_condition","output")
LIMITED="AVAILABLE WITH LIMITED EVIDENCE"
def build():
 old=json.loads((ROOT/"validation/global_output_batch8/INVENTORY.json").read_text());A=json.loads((HERE/"A_EVIDENCE.json").read_text())["models"];B=json.loads((HERE/"B_EVIDENCE.json").read_text())["models"];U=json.loads((HERE/"U_EVIDENCE.json").read_text())["models"];L=json.loads((HERE/"L_EVIDENCE.json").read_text())["models"];prod=json.loads((HERE/"PRODUCTION_EVIDENCE.json").read_text())
 assert prod["base_acceptance_run"]==47544927558 and prod["base_tests_passed"]==19 and prod["actual_scalar_and_link_acceptance"]
 assert prod["tests_passed"]>=14 or(prod.get("reused_successful_scalar_run")==47546383168 and prod["tests_passed"]==4 and prod["reused_scalar_tests_passed"]==10 and prod["scalar_unique_tests_verified"]==14)
 mapping={"MRasch2D_CFA":"Rasch_2","M2PL2D_CFA":"2PL_2_cached","MPCM2D_CFA":"PCM_2","MGPCM2D_CFA":"GPCM_2","MGRM2D_CFA":"GRM_2","MNRM2D_CFA":"NRM_2","MRasch3D_CFA":"Rasch_3","M2PL3D_CFA":"2PL_3","MPCM3D_CFA":"PCM_3","MGPCM3D_CFA":"GPCM_3","MGRM3D_CFA":"GRM_3"}
 def passed(r):return bool(r.get("passed")and r.get("gates")and all(r["gates"].values()))
 changes=[];cells=old["cells"]
 for c in cells:
  c["before"]=c["after"];ref=None;reason=None;scope=None
  if c["model"]=="observed_score"and c["output"]=="equated_score_SEE"and passed(A.get(c["estimator"],{})):
   ref="A_EVIDENCE.json";scope="Three64-replicate same-draw bootstrap profiles; two positive saturated joint multinomial Gauss SG/NEAT-CE bandwidth-conditional profiles. No CI coverage."
   reason="Actual equate2.0.9/bootstrap.freqtab or kequate1.6.4/getSee agreement, actual production adapter and shared first-click/export/replay contracts. Numerical LIMITED only."
  elif c["module"]=="MIRT"and c["model"]in mapping and c["estimator"]=="ML"and c["data_condition"]=="partial"and c["output"]in("item_SE_vector","full_item_covariance")and passed(B.get(mapping[c["model"]],{})):
   ref="B_EVIDENCE.json";scope="Exact registered2D/3D GH15^q pure-item partial profiles, zero means/unit variances/free correlations; all observed-response/full nuisance cross blocks; regular stationary runtime only. M2PL2D uses originalN400/J10 cached calibration."
   reason="Independent matched partial calibration (archived M2PL reused) and full fixed-center R information pass original gates. Actual all-profile adapters/shared exports and genuine partial binary/categorical first-click/numeric offline replay passed. Conditional curvature, not universal calibration/coverage."
  elif c["data_condition"]=="matched_anchor_complete"and c["before"]=="REQUIRES NUMERICAL VALIDATION"and c["output"]in("link_SE_A","link_SE_B","link_covariance_AB"):
   method={"A=1_mean_shift":"mean (A=1)","Haebara":"haebara","Stocking-Lord":"stocking-lord"}.get(c["estimator"]);r=L.get(c["model"],{}).get("methods",{}).get(method,{})
   if passed(r):
    ref="L_EVIDENCE.json";scope="1PL fixed mean shift or2PL Haebara/Stocking-Lord; exact full ML form covariance profiles, independent cohorts, all anchors, D1/GH30/N01. No CI/coverage."
    reason="Actual equateIRT2.5.2 modIRT(var=)/direc/varAB matches full joint ML covariance propagation. Genuine hash-matched covariance packets, explicit cohort independence, production export and numeric replay; no MAP/diagonal substitutes."
  elif c["module"]=="IRT"and "partial"in c["data_condition"]and c["before"]=="UNSUPPORTED RUNTIME"and "Wald"not in c["output"]:
   r=U.get("partial_"+c["model"]+"_"+c["estimator"],{})
   allowed=c["output"].endswith("_curvature_SE")or c["output"]in("item_steps_SE","item_category_slopes_SE","item_category_intercepts_SE","full_item_covariance")
   if allowed and passed(r):
    ref="U_EVIDENCE.json";scope="Exact archived scalar partial profile:1PL fixed/common N1000/J10,2PL N1200/J10,PCM/NRM N500/J8/C4; GH61/max1000/tol1e-8/N01; regular stationary, unchanged physical priors."
    reason="Independent actual R probtrace likelihood with stats::optim physical-prior objective and full numDeriv joint information passes all gates; native likelihood and masks preserved. Numerical curvature only. MAP SD is posterior curvature, not frequentist sampling SE. Actual first-click/export/replay and no-refit contracts."
  if ref:
   assert c["before"]in("REQUIRES NUMERICAL VALIDATION","UNSUPPORTED RUNTIME")
   c.update(after=LIMITED,reason=reason,evidence="validation/mega_scientific_closure/"+ref,availability_scope=scope,validation_layer="numerical_limited")
   changes.append(dict(cell_id="|".join(str(c[k])for k in FIELDS),before=c["before"],after=c["after"],evidence=c["evidence"],scope=scope))
 keys=[tuple(c[k]for k in FIELDS)for c in cells];assert len(keys)==len(set(keys))==699
 # Exact historical inferential cells remain unchanged; no numerical-to-inferential promotion.
 assert sum(c["after"]=="REQUIRES INFERENTIAL VALIDATION"for c in cells)==101
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,new_limited_cells=len(changes),recovered_cell_ids=[c["cell_id"]for c in changes],recovery_by_original_status=dict(Counter(c["before"]for c in changes)),inferential_cells_closed=0,avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,omitted_scope_manifest=old["omitted_scope_manifest"]),changes
def main():
 d,changes=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n");(HERE/"RECOVERED_CELLS.json").write_text(json.dumps(changes,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("MEGA_ACTUAL_COUNTS="+json.dumps({k:v for k,v in d.items()if k not in("cells","recovered_cell_ids")}))
if __name__=="__main__":main()
