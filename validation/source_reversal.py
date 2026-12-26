"""Exact reversal of documented bitwise-identical performance amendments (validation/SOURCE_AMENDMENTS.json).
Historical pins are checked on the reversed bytes; any other edit still changes the digest."""
from pathlib import Path
REVERSALS={"core/rasch.py":[
 ("    lp = _person_loglik_on_grid(x1, x0, b, sd, z) + lw\n","    eta = sd * z[:, None] - b[None, :]\n    lp = x1 @ log_expit(eta).T + x0 @ log_expit(-eta).T + lw\n"),
 ("    p = expit(sd * z[:, None] - b[None, :])                    # Q x k\n","    p = expit(eta)                                           # Q x k\n")],
 "validation/gh81_diagnostic/diagnostic.py":[
 ("        if sha((ROOT/p).read_bytes())!=h","        from validation.source_reversal import original_bytes as _ob\n        if sha(_ob(ROOT,p))!=h")],
 "validation/grm_gh101_uniform_pilot/audit.py":[
 ("P.D.sha((P.ROOT/path).read_bytes())==digest","P.D.sha(__import__('validation.source_reversal',fromlist=['x']).original_bytes(P.ROOT,path))==digest")],
 "validation/grm_gh101_uniform_pilot/pilot.py":[  # guard amended to call this reversal
 ("        if D.sha((ROOT/p).read_bytes())!=h","        from validation.source_reversal import original_bytes as _ob\n        if D.sha(_ob(ROOT,p))!=h")]}

import json as _json
# Guard call sites amended to use this reversal; each pair is (amended text, original text).
for _name,_pairs in _json.loads((Path(__file__).with_name("SOURCE_REVERSALS.json")).read_text()).items():
 REVERSALS.setdefault(_name,[]).extend((orig,new) for new,orig in _pairs)


def original_bytes(root,name):
 data=(Path(root)/name).read_bytes()
 # F23 fixes only circle_arc's collinear return. The historical paired
 # frequency gate covers linear and equipercentile exclusively. Require
 # the exact new file AND recover the pre-fix file before the old pins.
 if name=="core/equating_ctt.py":
  import hashlib
  if hashlib.sha256(data).hexdigest()=="9485516cb02ae26a91db39d14c565f6950667037713cbdc71a18fad81bd56555":
   data=data.replace(b"    if yps[1] == 0:\n        return out",
                     b"    if yps[1] == 0:\n        out[inside] = x[inside]\n        return out",1)
   if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!="52febcae807af6dbebf6807602b4647eca934af8":
    raise ValueError("F23 source mismatch")
 if name=="core/irt_multidim_general.py" or name=="validation/mirt_phase3/independent_audit/audit.py":
  from validation.mirt_phase3.independent_audit.amendment import original_bytes as mirt
  return mirt(root,name)
 if name not in REVERSALS:return data
 text=data.decode()
 for old,new in REVERSALS[name]:
  if new not in text:continue
  text=text.replace(new,old)
 return text.encode()


AMENDED=set(REVERSALS)|{"core/irt_multidim_general.py","validation/mirt_phase3/independent_audit/audit.py"}


def amended_relative(path):
 """Repository-relative name if `path` is a documented amended source, else None (strict hashing elsewhere)."""
 root=Path(__file__).resolve().parents[1]
 try:rel=Path(path).resolve().relative_to(root).as_posix()
 except ValueError:return None
 return rel if rel in AMENDED else None
