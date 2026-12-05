import json,traceback
from pathlib import Path
import numpy as np
from validation.mega_scientific_closure.link_kernel import covariance
ROOT=Path("validation-output/mega/univariate");out=Path("validation-output/mega/link");out.mkdir(parents=True,exist_ok=True)
records={}
for case,fs in(("1PL_fixed",("A","B")),("2PL",("R","F")),("3PL",("A","B"))):
 d=out/case;d.mkdir(exist_ok=True);rec=dict(passed=False,new_calibrations=0)
 try:
  cases=[ROOT/f"link_{case}_ML_{f}"for f in fs];cfg=[json.loads((p/"CONFIG.json").read_text())for p in cases];P=[json.loads((p/"Python_INFORMATION.json").read_text())for p in cases];R=[json.loads((p/"R_INFORMATION.json").read_text())for p in cases]
  assert all(p["preflight"]for p in P)and all(r["passed"]for r in R),"Validated full ML form covariance prerequisite absent"
  assert all(c["estimation"]=="ML"and c["design"]=="link"for c in cfg)
  J=cfg[0]["J"];assert cfg[1]["J"]==J;vs=[np.asarray(p["center"])for p in P];covs=[np.asarray(p["covariance"])for p in P]
  for p,r in zip(P,R):
   a=np.asarray(p["covariance"]);b=np.asarray(r["covariance"]);s=np.sqrt(np.diag(b));assert np.max(abs(a-b)/(s[:,None]*s[None,:]))<=.001
  fixed=case=="1PL_fixed";three=case=="3PL";methods=("mean (A=1)",)if fixed else("haebara","stocking-lord")
  inputs=dict(case=case,J=J,centers=[v.tolist()for v in vs],covariances=[v.tolist()for v in covs],parameter_order="b"if fixed else"a,b,c"if three else"a,b",independent_forms=True,cross_form_covariance="zero justified by disjoint independent synthetic cohorts; not inferred from missing input",full_joint_ML=True,GH61=True,anchors=[f"M{j+1:03}"for j in range(J)])
  (d/"INPUT.json").write_text(json.dumps(inputs,indent=2)+"\n")
  results={}
  for method in methods:
   z=covariance(*vs,*covs,J,method,fixed=fixed,three=three);results[method]={k:v.tolist()if hasattr(v,"tolist")else v for k,v in z.items()}
  (d/"Python.json").write_text(json.dumps(results,indent=2)+"\n");rec.update(passed=True,methods=list(methods))
 except Exception:rec["error"]=traceback.format_exc()
 records[case]=rec
(out/"PREREQUISITES.json").write_text(json.dumps(records,indent=2)+"\n");print("MEGA_LINK_PREREQUISITES="+json.dumps(records))
