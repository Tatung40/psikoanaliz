"""Classify remaining historical anchors without changing certification status."""
import json
from collections import Counter
from pathlib import Path
from validation.global_output_closure.master_second_inventory import build
HERE=Path(__file__).resolve().parent
def classify(c):
 status=c["after"];model=c["model"];output=c["output"];est=c["estimator"];module=c["module"]
 if status=="REQUIRES INFERENTIAL VALIDATION":
  return "inferential","Prospective matched-estimand analytical/archived or dataset-cluster coverage/TypeI/FWER evidence required; numerical agreement alone is insufficient.","MASTER_REPORT.md"
 if status=="NOT APPLICABLE":return "structural","Historical structural NA retained, not avoidable withholding.",None
 if status=="METHODOLOGICALLY UNDEFINED":return "estimand_definition","Meaningful estimand/explicit category scores or design definition required; no invented value.",None
 if module=="MFRM":
  return "engine_and_reference_scope","Historical TAM/interaction/ZSTD scope remains separate. Prior failed TAM configurations preserved; optional native GH normal MML is an independently qualified alternative, not TAM equivalence or an interaction certificate.","MASTER_SECOND_MFRM_EVIDENCE.json"
 if module=="Equating":
  if "3PL"in model:return "regular_sampling_covariance_prerequisite","No matched regular form-specific full ML covariance pair passing original gates; prior boundary failure preserved. No MAP/diagonal substitution.","MASTER_SECOND_RESUME.md"
  return "independent_reference_or_estimand","No scope-matched independent uncertainty reference accepted for this anchor; point linking/SEE evidence does not certify CI or unsupported models.","MASTER_SECOND_RESUME.md"
 if model=="MNRM3D_CFA":
  return "stationary_partial_center_prerequisite","Complete archived point is validated; no eligible stationary partial-data archive. Complete center cannot substitute for masked-data calibration.","MASTER_SECOND_RESUME.md"
 if module=="GTheory":return "design_and_estimator_scope","Identifiable boundary-zero point evidence retained; other designs/multivariate REML/PRMSE need matched independent references. No MoM-for-REML substitution.","MASTER_GT_BOUNDARY_EVIDENCE.json"
 if "Wald"in est or "CI"in output or "confidence"in output:
  return "inferential_or_regular_information_prerequisite","Historical runtime label retained; runtime availability and confidence validity are separate. Original regularity, full covariance and inference gates required.","MASTER_REPORT.md"
 if "4PL"in model:
  return "protected_regular_identification_scope","Original 4PL c/d restrictions and failed evidence retained. Claude experimental MG4PL research excluded, not inspected/executed/integrated.","MASTER_SECOND_RESUME.md"
 if "3PL"in model:
  return "independent_calibration_or_information_prerequisite","Prior failures/timeouts are incomplete evidence, not impossibility. No repeated failed optimization or unsupported new scope.","MASTER_SECOND_RESUME.md"
 if model=="NRM":
  return "statistic_definition_and_reference","Existing label-invariant fixed-score X2/G2 is descriptive and distinct from nominal S-X2; weighted total posterior proof does not replace a different statistic.","MASTER_SECOND_NRM_TOTAL_EVIDENCE.json"
 return "unresolved_scope_reference","No newly accepted scope-matched evidence for this exact historical anchor. Retained as unresolved, not a confirmed source defect or mathematical impossibility.",None
def build_classification(d):
 rows=[]
 for c in d["cells"]:
  if c["after"]in("AVAILABLE AND VALIDATED","AVAILABLE WITH LIMITED EVIDENCE"):continue
  layer,why,evidence=classify(c)
  rows.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],historical_status=c["after"],barrier_layer=layer,reason=why,evidence=evidence,confirmed_software_defect=False,mathematical_impossibility=False,new_certificate=False))
 return dict(schema="master-second-remaining-classification-v1",platform_exhaustive=False,historical_denominator=699,records=rows,counts_by_historical_status=dict(Counter(x["historical_status"]for x in rows)),counts_by_barrier=dict(Counter(x["barrier_layer"]for x in rows)),classification_is_not_closure=True,global_avoidable_numerical_gaps=None,global_avoidable_runtime_gaps=None,global_avoidable_production_gaps=None,global_avoidable_inferential_gaps=None,source_candidates_are_defects=False)
if __name__=="__main__":
 d,*_=build();value=build_classification(d)
 (HERE/"MASTER_SECOND_REMAINING_CLASSIFICATION.json").write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
 print("SECOND_REMAINING="+json.dumps(value["counts_by_historical_status"]),flush=True)
