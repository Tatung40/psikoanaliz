"""Actual R postfit arrays, original fixed parameters, zero calibrations."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,mirt
from validation.binary_methods.compare import native
def run(root):
 root=Path(root);report=json.loads((root/"report.json").read_text())
 for case,record in report["cases"].items():
  folder=root/case
  if not (folder/"R_postfit_reference.json").exists():continue
  p=pd.read_csv(folder/"Python_items.csv").assign(c=0.,d=1.);obj=native("1PL"if case=="1PL_fixed"else"2PL",p);x=pd.read_csv(folder/"data.csv").to_numpy(int);grid=np.linspace(-4,4,81)[:,None]
  probability=np.asarray(obj.probability(grid));info=np.column_stack([obj.information(grid,item_idx=i)for i in range(len(p))])
  score=mirt.fscores(obj,x,method="EAP",n_quadpts=241)
  rs=pd.read_csv(folder/"R_EAP.csv").to_numpy()
  diffs=dict(probability=float(np.max(abs(probability-pd.read_csv(folder/"R_probability.csv").to_numpy()))),
   information=float(np.max(abs(info-pd.read_csv(folder/"R_information.csv").to_numpy()))),
   test_information=float(np.max(abs(info.sum(1)-pd.read_csv(folder/"R_test_information.csv").to_numpy().ravel()))),
   EAP=float(np.max(abs(np.asarray(score.theta).ravel()-rs[:,0]))),
   posterior_SD=float(np.max(abs(np.asarray(score.standard_error).ravel()-rs[:,1]))))
  record["actual_R_postfit"]=dict(max_diff=diffs,persons=len(x),reference=json.loads((folder/"R_postfit_reference.json").read_text()))
  gates=record.setdefault("gates",{})
  for key,limit in (("probability",1e-4),("information",.001),("test_information",.001),("EAP",.001),("posterior_SD",.001)):gates[key]=diffs[key]<=limit
  record["status"]="PASS_NUMERICAL_ONLY"if all(gates.values())else"FAIL"
 (root/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
 print("ITEM_MAP_POSTFIT_REPORT="+json.dumps(report))
 archive={str(p.relative_to(root)):p.read_text()for p in root.rglob("*")if p.is_file()and p.suffix in(".json",".csv",".txt")and p.name!="data.csv"}
 print("ITEM_MAP_POSTFIT_ARCHIVE="+json.dumps(archive))
if __name__=="__main__":run(sys.argv[1])
