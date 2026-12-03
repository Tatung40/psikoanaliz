"""Explicit, non-overlapping output census. This is not a certification registry."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
AV="AVAILABLE AND VALIDATED";LI="AVAILABLE WITH LIMITED EVIDENCE";AW="AVOIDABLE WITHHOLDING"
NV="REQUIRES NUMERICAL VALIDATION";IV="REQUIRES INFERENTIAL VALIDATION"
UD="METHODOLOGICALLY UNDEFINED";UR="UNSUPPORTED RUNTIME";NA="NOT APPLICABLE"
STATUSES=(AV,LI,AW,NV,IV,UD,UR,NA)
def build():
 rows=[]
 def add(module,model,estimator,condition,output,status,reason,evidence,before=None,layer="numerical"):
  rows.append(dict(module=module,model=model,estimator=estimator,data_condition=condition,output=output,before=before or status,after=status,reason=reason,evidence=evidence,validation_layer=layer))
 def several(module,model,estimator,condition,outputs,status,reason,evidence,before=None,layer="numerical"):
  for output in outputs:add(module,model,estimator,condition,output,status,reason,evidence,before,layer)
 # New eligibility is actual runtime availability, not a manually promoted registry cell.
 rsm_ready=False
 if (ROOT/"core/irt_rsm_person_methods.py").exists():
  from core.irt_rsm_person_methods import supported_methods
  rsm_ready=all(x in supported_methods()for x in("MAP","MLE","EAPsum"))
 for method,outputs in dict(MAP=("posterior_mode","inverse_logposterior_curvature_SD"),MLE=("likelihood_mode","expected_Fisher_SE"),EAPsum=("score_posterior_mean","score_posterior_SD")).items():
  for condition in("complete_nonextreme","complete_extreme","partial_observed","fully_missing"):
   scope="rsm_se_frozen_sigma_point/"+condition
   if method=="MLE"and condition in("complete_extreme","fully_missing"):
    status=UD;reason="Finite MLE is infinite at ordinal extremes or unidentified without responses."
   elif condition=="fully_missing":
    status=NA;reason="Prior-only quantities are not response-based person estimates."
   elif method=="EAPsum"and condition=="partial_observed":
    status=UR;reason="Observed-form sum-posterior path is not implemented/validated; never impute or substitute pattern EAP."
   else:
    status=AV if rsm_ready else AW;reason="Actual R mirt1.48 fixed-point reference; free sigma=.978298816, J8/C4, only registered diagnostic patterns; no population coverage."
   several("IRT","RSM",method,scope,outputs,status,reason,"validation/global_output_batch2/RSM_EVIDENCE.json",NV if status in(AV,AW)else status)
   if status in(AV,AW):add("IRT","RSM",method,scope,"frequentist_person_CI95",IV,"Conditional curvature/posterior SD is not repeated-calibration coverage evidence.","validation/global_output_batch2/PROTOCOL.json",layer="inferential")
 several("IRT","RSM","WLE","rsm_se_original300","theta expected_information_SE".split(),AV,"Existing matched expected Fisher WLE definition; weighted-objective curvature is different.","validation/rsm_se/EVIDENCE.json")
 several("IRT","RSM","EAP","existing_production_default","posterior_mean posterior_SD".split(),LI,"Existing GH61 implementation unchanged; new EAPsum record is not relabelled as an EAP comparison.","core/irt_rsm.py")
 # Existing MIRT fixed-coefficient records are reused, not general calibration certificates.
 for model in("M255_fixed_GPCM2D","EFA_fixed_GPCM2D"):
  for output in ("MAP","test_information_matrix","posterior_covariance_matrix"):
   proof="validation/mirt_numerical_closure/MAP_KKT_EVIDENCE.json"if output=="MAP"and model=="M255_fixed_GPCM2D"else"validation/mirt_numerical_closure/MICRO_EVIDENCE.json"
   add("MIRT",model,"conditional fixed-point","existing32_complete/GH15^2",output,AV,"Existing records (#245/#246), exact coefficients/patterns/grid only; no arbitrary fit or coverage claim.",proof)
  for condition in("existing32_complete","partial_observed","fully_missing"):
   status=NV if condition!="fully_missing"else UD
   several("MIRT",model,"WLE",condition,["theta_vector","weighted_curvature_SD_vector","weighted_curvature_covariance"],status,"WLE remains withheld: strict R convergence/metric gates failed; partial rows not independently compared; no-data estimates undefined.","validation/global_output_batch2/WLE_AGGREGATE.json")
  add("MIRT",model,"WLE","existing32_complete","frequentist_person_confidence_region95",IV,"Numerical weighted Hessian is not confidence-region coverage.","validation/global_output_batch2/MIRT_WLE_PROTOCOL.json",layer="inferential")
 # Audit actual binary output gates separately from alternative P1 certificates.
 parameters={"1PL_fixed":["b"],"1PL_common":["a","b"],"2PL":["a","b"],"3PL":["a","b","c"],"4PL":["a","b","c","d"]}
 for model,pars in parameters.items():
  for estimator in("ML","MAP"):
   for condition in("regular_complete_outside_registered_inference_scope","regular_partial_outside_registered_inference_scope"):
    for p in pars:
     no_cov=estimator=="MAP"and model in("1PL_fixed","1PL_common","2PL")
     add("IRT",model,estimator,condition,"item_"+p+"_curvature_SE",UR if "partial"in condition else NV if no_cov else LI,"Incomplete item calibration is rejected by the adapter. MAP1/2 SE is explicitly gated pending validation (vcov may exist); other complete-data curvature is available with limits.","core/irt_binary_inference.py")
     shown=(model in("1PL_fixed","1PL_common","2PL")and estimator=="ML")or(model=="3PL"and estimator=="MAP"and p=="a")
     add("IRT",model,estimator,condition,"item_"+p+"_Wald_CI95",UR if "partial"in condition else LI if shown else IV,"Actual adapter/runtime and Wald gates; 4PL ML always closed and old4PL c/d Wald stays closed. Scoped one-step/C(alpha) records are separate estimands, preserved.","core/irt_binary_inference.py",layer="inferential")
 # P4-C1 blocks are explicit parameter vectors, not model-level certification headings.
 blocks={"GRM":["discrimination","thresholds"],"PCM":["steps"],"GPCM":["discrimination","steps"],"NRM":["category_slopes","category_intercepts"]}
 for model,pars in blocks.items():
  for block in pars:
   several("IRT",model,"ML","P4-C1_N2000_J10_C4_GH21",["item_"+block+"_SE","item_"+block+"_Wald_CI95"],AV,"Existing seven P4-C1 records; exact registered generator/settings and NRM Oakes restriction.","core/polytomous_certification.py",layer="scoped inference")
   for cond in("other_regular_complete","other_regular_partial"):
    add("IRT",model,"ML",cond,"item_"+block+"_SE",UR if "partial"in cond else NV,"Incomplete item calibration is rejected by the adapter. Current production couples SE to P4-C1; additional true free-center covariance evidence is needed before separating the numerical SE gate.","core/polytomous_inference.py")
    add("IRT",model,"ML",cond,"item_"+block+"_Wald_CI95",UR if "partial"in cond else IV,"No incomplete-data calibration in this adapter; no extrapolation of coverage beyond P4-C1; do not turn a Hessian match into coverage.","core/polytomous_inference.py",layer="inferential")
  for cond in("other_regular_complete","other_regular_partial"):add("IRT",model,"ML",cond,"full_item_covariance",UR if "partial"in cond else NV,"Incomplete item calibration is rejected in the unidimensional adapter; otherwise valid free-parameter center/constraints and actual R observed-information evaluation required; fixed/non-estimated coefficients do not imply covariance.","core/polytomous_inference.py")
 for model in("M2PL","MGRM","MGPCM","MPCM","MRasch","MNRM"):
  for q in(2,3):
   for cond in("complete","partial"):
    several("MIRT",model+str(q)+"D_CFA","ML",cond,["full_item_covariance","item_SE_vector"],NV,"No new multidimensional item covariance reference was executed; full identification/Jacobian needed.","core/irt_mirt_production.py")
    add("MIRT",model+str(q)+"D_CFA","ML",cond,"item_CI95",IV,"Numerical covariance alone cannot support interval coverage.","core/irt_mirt_production.py",layer="inferential")
 # Equating: covariance propagation and coverage are distinct targets.
 for model in("2PL","3PL","GRM","GPCM"):
  for estimator in("Haebara","Stocking-Lord"):
   several("Equating",model,estimator,"matched_anchor_complete",["link_SE_A","link_SE_B","link_covariance_AB"],NV,"Actual independent item covariance and anchor uncertainty are required; existing point links are not SE references.","core/equating_scope.py")
   add("Equating",model,estimator,"matched_anchor_complete","link_confidence_region95",IV,"No coverage evidence; do not treat a propagation identity as inferential validity.","core/equating_scope.py",layer="inferential")
 for model in("1PL_fixed","PCM"):
  several("Equating",model,"A=1_mean_shift","matched_anchor_complete",["link_SE_B"],NV,"Location-only uncertainty needs valid joint item covariance.","core/equating_scope.py")
  add("Equating",model,"A=1_mean_shift","matched_anchor_complete","link_SE_A",NA,"A=1 is fixed, not an estimated scale parameter.","core/equating_scope.py")
 for estimator in("EG_linear","SG_linear","EG_equipercentile","SG_equipercentile","kernel_EG","kernel_SG","kernel_NEAT"):
  add("Equating","observed_score",estimator,"registered_frequency_input","equated_score_SEE",NV,"equate/kequate propagation or bootstrap must match design and covariance; not executed in this batch.","core/equating_scope.py")
  add("Equating","observed_score",estimator,"registered_frequency_input","equated_score_CI95",IV,"SEE and interval coverage require separate evidence.","core/equating_scope.py",layer="inferential")
 # Five closed MFRM groups decomposed into actual outputs, not counted as headings.
 for cond in("connected_complete","connected_missing_cells"):
  for out in("interaction_LR","interaction_coefficients","interaction_SE","infit_ZSTD","outfit_ZSTD"):
   add("MFRM","TAM_three_facet_RSM","MML",cond,out,NV,"Existing cross-engine convergence/reference gap; no failed TAM calibration repeated.","validation/mfrm/PROTOCOL.json")
  add("MFRM","TAM_three_facet_RSM","MML",cond,"interaction_LR_p",IV,"Requires valid nested fits and justified null reference; not automatically chi-square.","validation/mfrm/PROTOCOL.json",layer="inferential")
  several("MFRM","TAM_four_facet_RSM","MML",cond,["item_and_facet_parameters","joint_parameter_covariance","person_EAP","person_posterior_SD","person_WLE","person_WLE_SE","logLik","category_probabilities"],NV,"No independent converged four-facet reference; failed evidence preserved, not mathematical impossibility.","validation/mfrm/PROTOCOL.json")
 # Nominal alternatives never impose an ordinal category-total interpretation.
 for cond in("complete_nominal","partial_nominal"):
  for estimator in("nominal_G2","nominal_score_test"):
   add("IRT","NRM",estimator,cond,"item_fit_statistic",NV,"Must match actual nominal R API/null and label invariance; new statistic is not ordinary ordinal S-X2.","validation/global_output_closure/NEXT_GAPS.md")
   add("IRT","NRM",estimator,cond,"item_fit_p",IV,"Nominal refit-based size/power/cluster MCSE required before inference.","validation/global_output_closure/NEXT_GAPS.md",layer="inferential")
  several("IRT","NRM","EAPsum_with_explicit_score_weights",cond,["theta","posterior_SD"],UR,"A weighted-score target can be defined, but current runtime has no verified weighted nominal sum-score interface.","core/irt_polytomous_methods.py")
 add("IRT","NRM","automatic_ordinal_EAPsum","unspecified_nominal_score_weights","label_invariant_total_score_theta",UD,"Unordered category labels do not define an ordinal total-score estimand; not a claim that all scored nominal models are impossible.","core/irt_polytomous_methods.py")
 # Existing independently executed rater reference fields.
 registry=json.loads((ROOT/"core/rater_methods.json").read_text())
 evidence=json.loads((ROOT/"validation/rater_reliability/evidence.json").read_text())
 for m in registry["methods"]:
  proof=evidence["status"][m["id"]]
  for out in m["outputs"]:
   add("Rater",m["id"],m["engine"],"registered_R_fixture/"+m["example"],out,AV if out in proof["validated_outputs"]else NV,"Existing numerical field reference only; inferential certificate retains its separate recorded scope.","validation/rater_reliability/evidence.json")
 # Reuse exact existing CTT numeric comparisons; no bootstrap/inference promotion.
 ctt=json.loads((ROOT/"validation/evidence/ctt_reference/COMPARISON.json").read_text())
 for r in ctt["rows"]:
  add("CTT",r["fixture"],"registered_psych_lavaan","original_fixture",r["statistic"],AV if r["agree"]else NV,"Existing numeric comparison; not a new interval/Type-I claim.","validation/evidence/ctt_reference/COMPARISON.json")
 # Existing deterministic missing-data fields; invalid fixtures remain explicit refusals.
 missing=json.loads((ROOT/"validation/missing_data_completion/EVIDENCE.json").read_text())
 for name,case in missing["results"].items():
  refusal=case["Python"]["status"]!="EXECUTED"
  outputs=["imputed_values"]if refusal else["processed_values","original_missing_mask","retained_row_identity","observed_values"]
  several("MissingData",name,case["method"],"registered_fixture",outputs,NA if refusal else AV,"Expected refusal for invalid data."if refusal else"Exact existing R deterministic fixture; no single-imputation uncertainty claim.","validation/missing_data_completion/EVIDENCE.json")
 several("MissingData","multivariate_normal","observed_data_EM","registered_gaussian_fixture",["mean_vector","covariance_matrix","observed_logLik","Little_statistic","Little_df"],AV,"Existing actual R numerical reference, normal-model conditions only.","validation/missing_data_completion/EVIDENCE.json")
 add("MissingData","multivariate_normal","Little","registered_gaussian_fixture","Little_p",LI,"Asymptotic normal-model p, not MCAR-mechanism certification.","validation/missing_data_completion/EVIDENCE.json",layer="inferential")
 several("MissingData","continuous_OLS","deterministic_single_imputation","registered_regression_fixture",["regression_coefficients","imputed_values"],AV,"Existing stats::lm reference; no residual draw or pooled uncertainty.","validation/missing_data_completion/EVIDENCE.json")
 for method in("mean","median","mode","KNN","deterministic_regression","normal_EM"):
  several("MissingData","single_imputed_analysis",method,"incomplete_input",["sampling_SE_after_imputation","CI95_after_imputation"],IV,"Single imputation does not propagate missing-data uncertainty; no Rubin pooling/coverage certificate.","validation/missing_data_completion/PROTOCOL.md",layer="inferential")
 add("MissingData","one_deterministic_imputation","Rubin_pooling","m=1","between_imputation_variance",UD,"Between-imputation variance has denominator m-1=0; multiple imputations are outside this batch.","validation/global_output_closure/NEXT_GAPS.md")
 # Existing GT comparisons, individual variance components and individual coefficients.
 gt=json.loads((ROOT/"validation/gtheory_advanced/evidence.json").read_text())
 for entry in gt["comparisons"]:
  r=entry["result"]
  if "design"not in r:
   for matrix in r.get("matrix_max_differences",{}):add("GTheory","two_dimensional_pxi","matrix_MoM","registered_balanced_fixture",matrix+"_covariance_matrix",AV,"Existing independent R polarization calculation, exact weights/design scope.","validation/gtheory_advanced/evidence.json")
   continue
  cond="original_balanced"if r["observations"]in(24,32,96)else"original_missing_cells"
  for component in r["variance_differences"]:add("GTheory",r["design"],"REML",cond,"variance_"+component,LI if r["singular"]else AV,"Existing R lmer mapping; singularity is retained, not hidden.","validation/gtheory_advanced/evidence.json")
  several("GTheory",r["design"],"REML",cond,["rho_squared","phi_squared","universe_variance","relative_error_variance","absolute_error_variance","relative_SEM","absolute_SEM"],NA if r["singular"]else AV,"Confirmed singular input: usable coefficients refused."if r["singular"]else"Existing exact registered balanced-target D-study/SEM reference.","validation/gtheory_advanced/evidence.json")
 for source in gt["profile_intervals"]:add("GTheory","p x i","REML_profile","registered_balanced_profile","variance_CI95_"+source["source"],LI,"Existing R profile interval; no new coverage certification.","validation/gtheory_advanced/evidence.json",layer="inferential")
 for method,output in(("PRMSE","PRMSE_coefficient"),("VAR","variance_component"),("general_multivariate_REML","universe_covariance_matrix")):add("GTheory",method,method,"other_unvalidated_designs",output,UR,"Unexecuted/unimplemented scope, not a proof of mathematical impossibility.","validation/global_output_closure/NEXT_GAPS.md")
 add("Dimensionality","KMO","KMO","usual_correlation_matrix","conventional_KMO_p",UD,"KMO is an adequacy index; no conventional registered null-test p exists. Bartlett p is a separate statistic.","core/dimensionality.py")
 # Confirmatory decisions are distinct from currently available screening outputs.
 for model,method in(("binary","MH"),("binary","LR"),("ordinal","Mantel"),("ordinal","ordinal_LR"),("ordinal","fixed_anchor_GRM_LR"),("2PL","Wald"),("1PL_free_sigma","Lord"),("2PL","Lord"),("binary","SIBTEST"),("binary","Raju")):
  add("DIF",model,method,"original_numerical_reference","screening_statistic",AV,"Existing numerical references retained; no general familywise guarantee.","validation/DIF_CERTIFICATION_MATRIX.md")
  add("DIF",model,method,"impact_heterogeneous_discrimination","confirmatory_DIF_decision",IV,"No general FWER certificate; screening-only p-values and concise impact warning retained.","validation/DIF_CERTIFICATION_MATRIX.md",layer="inferential")
 keys=[tuple(r[k]for k in("module","model","estimator","data_condition","output"))for r in rows]
 assert len(keys)==len(set(keys)),"Overlapping output cells"
 for r in rows:
  assert r["before"]in STATUSES and r["after"]in STATUSES and r["reason"]and(ROOT/r["evidence"]).is_file()
 return dict(schema=1,inventory_kind="Explicit Batch2 output frontier plus preserved reference census; NOT a universal Cartesian product",platform_exhaustive=False,scope_exclusions=["Not every graph/table/formattable representation is an independent statistical cell.","Unenumerated analysis routes and unregistered estimands are not implicitly certified or counted zero.","Scoped P1/P2/P3 certificates remain in their authoritative registries; this inventory does not replace them."],counts_before=dict(Counter(r["before"]for r in rows)),counts_after=dict(Counter(r["after"]for r in rows)),total_cells=len(rows),avoidable_withholding_within_this_inventory=sum(r["after"]==AW for r in rows),global_avoidable_withholding_count=None,rsm_runtime_enabled=rsm_ready,cells=rows)
def execute(out):
 target=Path(out);target.mkdir(parents=True,exist_ok=True);result=build()
 (target/"INVENTORY.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
 with(target/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  writer=csv.DictWriter(f,fieldnames=list(result["cells"][0]));writer.writeheader();writer.writerows(result["cells"])
 print("B2_INVENTORY_COUNTS="+json.dumps({k:v for k,v in result.items()if k!="cells"},ensure_ascii=False))
 return result
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("out");execute(p.parse_args().out)
