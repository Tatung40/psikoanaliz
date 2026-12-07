from collections import Counter
def test_second_stage_exact_nonoverlapping_recoveries_and_preserved_certificates():
 from validation.global_output_closure.master_second_inventory import build
 d,all_changes,expanded,new=build()
 assert len(d["cells"])==699 and len(new)==16 and len(all_changes)==45
 assert Counter(x["before"]for x in new)=={"REQUIRES NUMERICAL VALIDATION":12,"UNSUPPORTED RUNTIME":4}
 assert all(c["after"]==c["before_second_tranche"]for c in d["cells"]if c["before_second_tranche"]in("REQUIRES INFERENTIAL VALIDATION","AVAILABLE AND VALIDATED","NOT APPLICABLE","METHODOLOGICALLY UNDEFINED")or c["module"]=="MFRM")
 assert all(c["after"]!="AVAILABLE AND VALIDATED"for c in new)
 assert expanded["qualified_scope_records"]==52 and expanded["independent_output_total"]is None
 assert not d["platform_exhaustive"] and d["global_avoidable_count"]is None
def test_free_A_PCM_and_native_MFRM_do_not_launder_parent_estimands():
 from validation.global_output_closure.master_second_inventory import build
 d,_,expanded,_=build()
 pcm=[r for r in expanded["records"]if "PCM_calibrated_forms_free_A_curve"in r["cell_id"]]
 assert len(pcm)==6 and all("NOT PCM/Rasch-preserving"in r["scope"]for r in pcm)
 m=[r for r in expanded["records"]if "native_normal_GH_MML"in r["cell_id"]]
 assert len(m)==32 and all("NOT TAM quadrature equivalence"in r["scope"]for r in m)
 assert all(c["after"]==c["before_second_tranche"]for c in d["cells"]if c["module"]=="MFRM")
