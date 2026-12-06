
"""Only compare archived independent mfrmr output; never re-run successful reference fits."""
import json,pandas as pd,numpy as np
from pathlib import Path
from core import mfrm as M
root=Path("validation-output/megaIII/mfrm");ref=pd.read_csv("validation/mfrm/reference.csv")
out={"cases":{},"independent_reference_fits":0,"Monte_Carlo":0,"unchanged_old_tolerances":True}
for case in ("four_facet","interaction_bias"):
 d=root/case
 try:
  s=json.loads((d/"RAW_DIAGNOSTICS.json").read_text());rr=ref[(ref.fixture==case)&(ref.engine=="mfrmr")]
  mo=rr[rr.kind=="model"].set_index("key").value
  assert s["converged"]and s["iterations"]<3000
  independent_key="interaction_loglik"if case=="interaction_bias"else"loglik"
  ll=abs(s["logLik"]-mo[independent_key]);gates={"convergence":True,"independent_logLik":ll<=.05}
  rec=dict(gates=gates,logLik_difference=ll,timing=json.loads((d/"EXECUTION.json").read_text()),new_calibrations=1)
  if case=="four_facet":
   raw=pd.read_csv(d/"ITEM_PARAMETERS.csv");params=M.unpack(raw,["rater","facet1"]);diffs=[]
   for f,orig in (("item","item_id"),("rater","rater_id"),("facet1","task_id")):
    for level,v in params[f].items():
     q=rr[(rr.kind=="element")&(rr.facet==orig)&(rr.level.astype(str)==str(level))&(rr.key=="Estimate")]
     assert len(q)==1,(f,level);diffs.append(abs(v-q.value.iloc[0]))
   step=rr[(rr.kind=="step")&(rr.key=="Estimate")].sort_values("level").value.to_numpy()
   stepdiff=float(np.max(abs(params["tau"]-step)))
   data=pd.read_csv(d/"long.csv");identity=abs(M.marginal_loglik(data,params,["rater","facet1"],s["mean"],s["variance"])-s["logLik"])
   sigma=abs(np.sqrt(s["variance"])-np.sqrt(mo["variance"]))
   gates.update(facets=max(diffs)<=.005,steps=stepdiff<=.005,sigma=sigma<=.005,likelihood_identity=identity<=1e-5)
   rec.update(facets_max=max(diffs),steps_max=stepdiff,sigma_difference=sigma,likelihood_identity=identity)
  else:
   old=pd.read_csv("validation/mfrm/tam_output/interaction_bias/summary.csv").set_index("key").value
   baseline=abs(old["loglik"]-mo["loglik"]);gates["archived_main_logLik"]=baseline<=.05
   rec.update(archived_main_difference=baseline,LR_difference=abs(2*(s["logLik"]-old["loglik"])-2*(mo["interaction_loglik"]-mo["loglik"])),no_new_LR_p_certificate=True,coefficient_covariance_reference_not_available=True)
  rec["passed"]=all(gates.values());out["cases"][case]=rec
 except Exception as e:out["cases"][case]=dict(passed=False,error=repr(e),timing=json.loads((d/"EXECUTION.json").read_text()))
(root/"AGGREGATE.json").write_text(json.dumps(out,indent=2,allow_nan=False));print("MEGAIII_MFRM_AGGREGATE="+json.dumps(out,allow_nan=False))
