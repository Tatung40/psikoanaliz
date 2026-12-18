"""Frozen reference regression. No refit, R invocation or Monte Carlo."""
import base64,hashlib,io,json,zlib,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from core.irt_nominal_fit import nominal_g2,nominal_x2
ROOT=Path(__file__).resolve().parents[1]
G=ROOT/"validation/global_output_closure"
class TestNRMScore(unittest.TestCase):
 def test_archived_complete_partial_and_permutation(self):
  e=json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())
  c=next(c for c in e["cases"] if c["model"]=="NRM")
  def unpack(k):
   b=zlib.decompress(base64.b64decode(c[k]["zlib_base64"]))
   self.assertEqual(hashlib.sha256(b).hexdigest(),c[k]["sha256"])
   return b
  x=pd.read_csv(io.BytesIO(unpack("data"))).to_numpy(float)
  theta=np.asarray(json.loads(unpack("R_raw"))["eap"],float)
  a=np.asarray(c["R_parameters"]["slopes"]);b=np.asarray(c["R_parameters"]["intercepts"])
  def probability(z):
   eta=z[:,0,None,None]*a[None,:,:]+b[None,:,:]
   p=np.exp(eta-eta.max(axis=2,keepdims=True));return p/p.sum(axis=2,keepdims=True)
  ev=json.loads((G/"NRM_SCORE_EVIDENCE.json").read_text())
  old=json.loads((ROOT/"validation/global_output_batch4/EVIDENCE.json").read_text())["nominal"]
  for cond in ("complete","partial"):
   with self.subTest(cond=cond):
    xx=x.copy()
    if cond=="partial":xx[(np.arange(xx.size).reshape(xx.shape)+1)%17==0]=np.nan
    v,t=nominal_x2(xx,theta,probability)
    np.testing.assert_allclose(v,ev["R"]["cases"][cond]["X2"],atol=1e-8,rtol=0)
    self.assertEqual([[r["N"] for r in item] for item in t],old[cond]["group_counts"])
    g2,gt=nominal_g2(xx,theta,probability)
    np.testing.assert_allclose(g2,old[cond]["Python_G2"],atol=1e-8,rtol=0)
    self.assertEqual(t,gt)
    for perm in ((2,0,3,1),(3,2,1,0)):
     perm=np.asarray(perm);y=xx.copy();use=np.isfinite(y);y[use]=np.argsort(perm)[y[use].astype(int)]
     vv,_=nominal_x2(y,theta,lambda z:probability(z)[:,:,perm])
     np.testing.assert_allclose(v,vv,atol=1e-8,rtol=0)
 def test_invalid_probability_and_zero_observed_category(self):
  x=np.zeros((20,1));theta=np.arange(20.)
  v,_=nominal_x2(x,theta,lambda z:np.array([[[.5,.5]]]))
  np.testing.assert_allclose(v,[20.],rtol=0,atol=1e-12)
  with self.assertRaises(ValueError):nominal_x2(x,theta,lambda z:np.array([[[1.,0.]]]))
 def test_inventory_scope(self):
  from validation.global_output_closure.nrm_score_inventory import TARGETS
  d=json.loads((G/"MASTER_INVENTORY.json").read_text())
  self.assertEqual(len(d["cells"]),699)
  self.assertEqual(d["counts_after"]["REQUIRES NUMERICAL VALIDATION"],2)
  self.assertEqual(d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"],101)
  self.assertEqual({c["stable_cell_id"] for c in d["cells"] if "before_nrm_score" in c},set(TARGETS.values()))
 def test_canonical_guard_rejects_other_changes(self):
  from validation.global_output_closure.nrm_score_inventory import verify_transition
  verify_transition()
  raw=(G/"MASTER_INVENTORY.json").read_bytes()
  d=json.loads(raw);d["cells"][0]["reason"]+=" altered"
  with self.assertRaises(AssertionError):
   verify_transition(json_bytes=(json.dumps(d,ensure_ascii=False,indent=2)+"\n").encode())
  with self.assertRaises(AssertionError):
   verify_transition(csv_bytes=(G/"MASTER_INVENTORY.csv").read_bytes()+b" ")
  with self.assertRaises(AssertionError):
   verify_transition(evidence_bytes=(G/"NRM_SCORE_EVIDENCE.json").read_bytes()+b" ")
if __name__=="__main__":unittest.main()
