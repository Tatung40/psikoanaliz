"""Public-fixture cache identity only, no fits/information/scoring or person exports."""
import base64,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from core.mfrm_native_gh import prepare_matrix
from core.mfrm_interaction_joint import _signature
ROOT=Path(__file__).resolve().parents[2]
def prepare():
 raw=pd.read_csv(ROOT/"examples/mfrm/interaction_bias.csv")
 d,r,f,l,persons,c,X,x=prepare_matrix(raw,"person_id","item_id","rater_id","score")
 x=x[np.argsort(np.asarray(persons))].copy()
 for profile in("complete","missing"):
  y=x.copy()
  if profile=="missing":y[(np.arange(300)[:,None]+2*np.arange(12)[None,:])%5==0]=np.nan
  path=ROOT/"validation/global_output_closure"/("MASTER_THIRD_INTERACTION_"+profile.upper()+"_PROOF.json");p=json.loads(path.read_text())
  p["reference_response_pattern_sha256"]=_signature(y)
  p["reference_source_sha256"]=hashlib.sha256((ROOT/"examples/mfrm/interaction_bias.csv").read_bytes()).hexdigest()
  path.write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n")
def emit():
 for profile in("COMPLETE","MISSING"):
  name="validation/global_output_closure/MASTER_THIRD_INTERACTION_"+profile+"_PROOF.json";b=(ROOT/name).read_bytes()
  print("THIRD_INTERACTION_CACHE_PROOF="+json.dumps(dict(path=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),git_blob_sha1=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
if __name__=="__main__":emit()if sys.argv[1:]==["emit"]else prepare()
