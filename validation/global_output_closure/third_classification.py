"""Honest blockers from actual closed attempts, not projected recoveries or impossibility claims."""
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def build():
 d=json.loads((HERE/"MASTER_INVENTORY.json").read_text());rows=[]
 for c in d["cells"]:
  status=c["after"]
  if status in("AVAILABLE AND VALIDATED","AVAILABLE WITH LIMITED EVIDENCE","NOT APPLICABLE"):continue
  ident=c["cell_id"];kind="UNCLASSIFIED"
  if status=="REQUIRES NUMERICAL VALIDATION":
   if c["model"]=="MNRM3D_CFA":kind="REGISTERED_NATIVE_INTERIOR_GATE_FAILED";reason="One masked archived-center continuation reached original slope bound5. Information/R reference not attempted. Not proof of nonidentifiability; no retry.";proof="MASTER_THIRD_NOMINAL_FAILURE.json"
   elif c["module"]=="Equating"and c["model"]=="3PL":kind="MATCHED_FULL_FORM_COVARIANCE_PREREQUISITE_FAILED";reason="Old form boundaries preserved. New prospective formX EM70 converged but strict interior gate failed; formY/R/linking skipped. No diagonal/MAP/dependence substitute; no retry.";proof="MASTER_THIRD_LINK3PL_FAILURE.json"
   else:kind="NOMINAL_NULL_AND_LABEL_INVARIANT_REFERENCE_UNRESOLVED";reason="Requested nominal score-test null and independent R statistic must match; existing distinct fixed-score category G2 and weighted EAPsum do not certify this cell. No ordinal S-X2 relabeling.";proof=None
  elif status=="UNSUPPORTED RUNTIME":
   if "4PL"in c["model"]:kind="PROTECTED_4PL_RESTRICTIONS";reason="Old c/d and regularity restrictions retained. Separate Claude/Psychometrika research not executed, inspected or integrated.";proof=None
   elif c["module"]=="GTheory":kind="EXISTING_UNIMPLEMENTED_OR_UNVALIDATED_SCOPE";reason="Broader PRMSE/VAR/multivariate REML mechanism needs exact estimand, identified covariance and independent R API; major new features require owner approval. MoM is not REML.";proof=None
   elif c["model"]=="3PL"and c["estimator"]=="ML":kind="INDEPENDENT_R_CALIBRATION_GATE_FAILED";reason="Analytic-gradient R code1/parameter gap.00262267>.001; old EM/PORT failures retained. No completed passing full partial3PL ML R information.";proof="MASTER_THIRD_3PL_FAILURE.json"
   elif"wald"in c["output"].lower()or"CI"in c["output"]or"ci"in c["output"]:kind="INFERENCE_PREREQUISITE_NOT_NUMERICAL_COVARIANCE";reason="Numerical curvature is not sampling coverage; preserve original inferential requirements.";proof=None
   else:kind="ORIGINAL_SCOPE_EVIDENCE_REMAINS_INSUFFICIENT";reason=c["reason"];proof=c.get("evidence")
  elif status=="REQUIRES INFERENTIAL VALIDATION":kind="ORIGINAL_INFERENTIAL_GATES_UNCHANGED";reason="Reuse archived evidence only for exact DGP/endpoints. Dataset-cluster MCSE, coverage/TypeI/FWER/power gates unchanged; no new coverageMC.2969 is not universal.";proof=None
  elif status=="METHODOLOGICALLY UNDEFINED":kind="ESTIMAND_UNDEFINED_IN_DECLARED_CONDITION";reason=c["reason"];proof=c.get("evidence")
  else:reason=c["reason"];proof=c.get("evidence")
  assert kind!="UNCLASSIFIED",ident
  rows.append(dict(cell_id=ident,stable_cell_id=c["stable_cell_id"],status=status,classification=kind,reason=reason,evidence=proof,original_reason=c["reason"],mathematical_impossibility_claim=False))
 assert Counter(r["status"]for r in rows)=={"REQUIRES NUMERICAL VALIDATION":10,"UNSUPPORTED RUNTIME":48,"REQUIRES INFERENTIAL VALIDATION":101,"METHODOLOGICALLY UNDEFINED":13}
 return dict(schema=1,records=rows,counts=dict(Counter(r["status"]for r in rows)),classified_blockers=len(rows),new_MC=0,global_avoidable_count=None,platform_exhaustive=False)
if __name__=="__main__":
 p=build();(HERE/"MASTER_THIRD_REMAINING_CLASSIFICATION.json").write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n");print("THIRD_BLOCKERS="+json.dumps(p["counts"]),flush=True)
