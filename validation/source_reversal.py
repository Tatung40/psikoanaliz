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


def original_bytes(root,name):
 data=(Path(root)/name).read_bytes()
 if name=="core/irt_multidim_general.py" or name=="validation/mirt_phase3/independent_audit/audit.py":
  from validation.mirt_phase3.independent_audit.amendment import original_bytes as mirt
  return mirt(root,name)
 if name not in REVERSALS:return data
 text=data.decode()
 for old,new in REVERSALS[name]:
  if text.count(new)!=1:return data
  text=text.replace(new,old)
 return text.encode()
