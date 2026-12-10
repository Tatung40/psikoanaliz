"""No-fit safeguards; scientific failures remain visible."""
import json
from pathlib import Path
import numpy as np
import pytest
from core import irt_multidim_general as E
from validation.mirt_phase3.independent_audit import audit as A

def pat():return np.repeat(np.eye(2,dtype=int),4,axis=0)
@pytest.mark.parametrize("bounds",[(-.1,.5),(0,1.1),(.4,.1),(0,float("nan")),(0,.5,1),(0,0)])
def test_invalid_asymptote_boxes_fail_before_calibration(bounds,monkeypatch):
 monkeypatch.setattr(E,"minimize",lambda *a,**k:pytest.fail("invalid domain must fail before optimizer"))
 with pytest.raises(ValueError):E.Specification(pat(),"4PL",True,True,True,c=.15,u=.85,c_bounds=bounds)
def test_overlapping_boxes_do_not_enforce_physical_order_and_are_withheld(monkeypatch):
 monkeypatch.setattr(E,"minimize",lambda *a,**k:pytest.fail("unsupported coupled domain must not reach optimizer"))
 assert 0<=.8<=.999 and .001<=.2<=1 and not .8<.2
 with pytest.raises(ValueError,match="coupled"):E.Specification(pat(),"4PL",True,True,True,c=.15,u=.85,c_bounds=(0,.999),u_bounds=(.001,1))
 with pytest.raises(ValueError,match="below fixed"):E.Specification(pat(),"4PL",True,True,False,c=.15,u=.85,c_bounds=(0,.999))
 with pytest.raises(ValueError,match="above fixed"):E.Specification(pat(),"4PL",True,False,True,c=.15,u=.85,u_bounds=(.001,1))
@pytest.mark.parametrize("family,fc,fu",[("3PL",False,False),("3PL",True,False),("4PL",False,False),("4PL",True,True)])
def test_existing_tight_scopes_are_bitwise_unchanged(family,fc,fu):
 kw=dict(c=.2,u=.85 if family=="4PL" else 1.)
 old=E.Specification(pat(),family,True,fc,fu,**kw)
 explicit=E.Specification(pat(),family,True,fc,fu,c_bounds=(0,.5),u_bounds=(.5,1),**kw)
 x,b=old.start_bounds();y,c=explicit.start_bounds()
 np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(b,c)
 theta=np.array([[0.,0.],[1.,-.5],[-2.,2.]])
 np.testing.assert_array_equal(E.probabilities(old,x,theta),E.probabilities(explicit,y,theta))
 np.testing.assert_array_equal(E.information(old,x,theta),E.information(explicit,y,theta))
def test_wide_free_c_with_fixed_unit_upper_remains_available():
 s=E.Specification(pat(),"3PL",True,True,False,c=.15,c_bounds=(0,.999),u_bounds=(.001,1))
 x,b=s.start_bounds();x[len(s.active)+s.j:len(s.active)+2*s.j]=.8
 assert np.isfinite(E.probabilities(s,x,np.zeros((1,2)))).all()
def test_all_six_original_reports_are_loaded_and_negative_evidence_retained():
 records=A.original_summary()
 assert len(records)==6 and len({r["name"] for r in records})==6
 assert sum(r["status"]=="FAIL" for r in records)==4
 assert sum(not r["R"]["converged"] for r in records)==2
 assert len(A.historical())==10
 assert A.sha(A.CRITERIA)==A.EXPECTED_CRITERIA
def test_only_two_missing_successful_caches_can_be_reconstructed(tmp_path,monkeypatch):
 monkeypatch.setattr(E,"fit",lambda *a,**k:pytest.fail("tests must never calibrate"))
 for name in A.FREE_NAMES[2:]:
  with pytest.raises(ValueError,match="two preregistered"):A.cache_fit(name,tmp_path)
 name=A.RECOVERY_NAMES[0];folder=A.PHASE/"free_closure"/name
 saved=dict(settings_sha256=A.sha(folder/"settings.json"),converged=False,parameters=[1.])
 A.dump(tmp_path/name/"PYTHON_FIT.json",saved)
 result,count=A.cache_fit(name,tmp_path)
 assert result==saved and count==0 and not result["converged"]
def test_posterior_handles_impossible_nodes_without_clipping_or_missing_imputation():
 y=np.array([[0,0],[1,1]])
 p=np.array([[0.,0.],[.5,.5],[1.,1.]])
 w=np.array([.2,.6,.2]);nodes=np.array([[-1.,0.],[0.,0.],[1.,0.]])
 ll,mean,cov=A.posterior(y,p,w,nodes)
 np.testing.assert_allclose(np.exp(ll),.35**2,atol=1e-16)
 np.testing.assert_allclose(mean[:,0],[-.2/.35,.2/.35],atol=1e-15)
 assert np.isfinite(cov).all()
def test_scientific_status_does_not_promote_closeness_to_inference():
 assert "No SE/CI" in (A.ROOT/"core/irt_multidim_general.py").read_text()
 from core import irt_multidim_general_report as report
 assert "SE/GA/p" in report.LIMITATION and "MAP" in report.LIMITATION
 assert len(report.CONFIG)==4

def test_legacy_structure_is_derived_from_actual_loading_pattern():
 cfg=dict(family="3PL",q=2,pattern=pat().tolist(),free_c=False,free_u=False)
 assert A.key(cfg)[2] is False
 cfg["pattern"][-1]=[1,1]
 assert A.key(cfg)[2] is True

def test_projected_gradient_mapping_distinguishes_roundoff_from_stationarity():
 x=np.array([np.nextafter(1.,0.)]);before=x.copy();box=[(0.,1.)]
 outward=A.box_stationarity(x,np.array([-5.]),box)
 assert abs(outward["exact"][0])==5 and abs(outward["mapping"][0])<np.finfo(float).eps
 assert outward["numerical_active"][0]==0
 inward=A.box_stationarity(x,np.array([5.]),box)
 assert inward["mapping"][0]>.9
 np.testing.assert_array_equal(x,before)
def test_missing_frozen_cache_never_falls_back_to_a_new_fit(tmp_path,monkeypatch):
 folder=tmp_path/"archive";folder.mkdir();A.dump(folder/"CACHED_PYTHON_FITS.json",{})
 monkeypatch.setattr(A,"HERE",folder)
 monkeypatch.setattr(E,"fit",lambda *a,**k:pytest.fail("No refit fallback"))
 with pytest.raises(RuntimeError,match="no refit fallback"):A.cache_fit(A.RECOVERY_NAMES[0],tmp_path/"output")

def test_actual_derivative_audit_uses_bounds_without_any_fitting():
 import pandas as pd
 spec=E.Specification(pat(),"3PL",True,True,False,c=.2)
 data=pd.read_csv("tests/fixtures/irt_b11/data_irt3pl_ok.csv").iloc[:30,:len(pat())].to_numpy()
 obj=E.Objective(data,spec,5);x,bounds=spec.start_bounds()
 result=A.derivative_audit(obj,x,bounds)
 assert len(result["finite_difference"])==2
 assert all(v["existing_derivative_contract"] for v in result["finite_difference"])
 assert len(result["unit_step_gradient_mapping"])==len(x)

def test_frozen_cache_and_first_audit_bytes_are_not_rewritten():
 import hashlib
 expected={"CACHED_PYTHON_FITS.json":"6b2ad9cc550526c014b0a12f58e34e1f5eef8127","FIRST_AUDIT.json":"9c5ea28ebc07f4b75b3fcba7e9687840d000921f"}
 for name,blob in expected.items():
  raw=(A.HERE/name).read_bytes()
  assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob

def test_scoped_source_amendment_preserves_frozen_kernel_and_rejects_unapproved_code():
 import hashlib
 from validation.source_pins import matches
 baseline=(A.HERE/"BASELINE_GENERAL.py.txt").read_bytes()
 current=(A.ROOT/"core/irt_multidim_general.py").read_bytes()
 blob=lambda raw:hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
 assert blob(baseline)=="8a506ce0650f4891ad7425f8e63f0035d6eeab99"
 marker=b" def unpack";restored=current.decode()
 for old,new in reversed(__import__("json").loads((A.HERE/"EVALUATION_REUSE_AMENDMENT.json").read_text())):restored=restored.replace(new,old)
 restored=restored.encode()  # exact reversal of the documented bitwise-identical evaluation-reuse amendment
 assert baseline[baseline.index(marker):]==restored[restored.index(marker):]
 assert matches("core/irt_multidim_general.py",blob(baseline),blob(current))
 assert not matches("core/irt_multidim_general.py",blob(baseline),"0"*40)
 assert not matches("core/irt_multidim_general.py",blob(baseline),blob(current+b"\n# unapproved"))

def test_reference_configuration_amendment_reverses_exactly_and_all_pins_pass():
 import hashlib
 from validation.source_pins import matches
 from validation.mirt_core_production.audit import audit as audit_all
 baseline=(A.HERE/"BASELINE_REFERENCE.R.txt").read_bytes()
 current=(A.PHASE/"reference.R").read_bytes()
 restored=current.replace(b" cb<-if(is.null(cfg$c_bounds))c(0,.5) else cfg$c_bounds\n ub<-if(is.null(cfg$u_bounds))c(.5,1) else cfg$u_bounds\n",b"")
 restored=restored.replace(b"sv$lbound[idx & sv$name=='g']<-cb[1];sv$ubound[idx & sv$name=='g']<-cb[2]",b"sv$lbound[idx & sv$name=='g']<-0;sv$ubound[idx & sv$name=='g']<-.5")
 restored=restored.replace(b"sv$lbound[idx & sv$name=='u']<-ub[1];sv$ubound[idx & sv$name=='u']<-ub[2]",b"sv$lbound[idx & sv$name=='u']<-.5;sv$ubound[idx & sv$name=='u']<-1")
 assert restored==baseline
 blob=lambda raw:hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
 assert blob(baseline)=="5154074500f3a96d7fbf06cf7bcc533475c600b9"
 assert matches("validation/mirt_phase3/reference.R",blob(baseline),blob(current))
 assert not matches("validation/mirt_phase3/reference.R",blob(baseline),"0"*40)
 proof=audit_all()
 assert proof["status"]=="PASS" and proof["new_calibrations"]==proof["new_R_calibrations"]==0

def test_phase2_integration_preserves_all_frozen_files_and_both_test_suites():
 import hashlib
 status=json.loads((A.HERE/"INTEGRATION_STATUS.json").read_text())
 assert status["phase2_merged"] and status["phase2_pr"]==242
 for row in status["phase2_paths"]:
  raw=(A.ROOT/row["path"]).read_bytes()
  assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==row["blob"],row["path"]
 entries=(A.ROOT/"tests/pr_suite.txt").read_text().splitlines()
 for entry in status["combined_suite_entries"]:assert entries.count(entry)==1
