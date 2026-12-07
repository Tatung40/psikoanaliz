import json
from pathlib import Path
import numpy as np
root=Path("validation-output/master/pcm_link");r=json.loads((root/"R_MEAN_RAW.json").read_text());assert r["passed"],r
ps=[json.loads((root/f/"Python_INFORMATION.json").read_text())for f in("X","Y")]
D=np.ones(24)/24;vb=sum(D@np.asarray(p["covariance"])@D for p in ps);B=np.mean(ps[1]["center"])-np.mean(ps[0]["center"])
d=dict(passed=bool(abs(np.sqrt(vb)-r["SE_B"])<=1e-5+.001*r["SE_B"]and abs(B-r["B"])<=1e-5),SE_B_max=abs(float(np.sqrt(vb))-r["SE_B"]),B_max=abs(float(B)-r["B"]),A=1,B=float(B),SE_B=float(np.sqrt(vb)),var_B=float(vb),full_form_covariance=True,sampling_covariance_definition="Inverse matched full marginalML observed information; numerical evidence, NOT coverage",new_cells=["Equating|PCM|A=1_mean_shift|matched_anchor_complete|link_SE_B"],no_CI_promotion=True)
(root/"LINK_COMPARISON.json").write_text(json.dumps(d,indent=2));print("MASTER_PCM_LINK="+json.dumps(d));assert d["passed"]
