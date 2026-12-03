"""Read installed SE APIs without fitting or generating data."""
import ast,inspect,json
from pathlib import Path
import mirt
root=Path(mirt.__file__).parent
print("B2_ITEM_SE_API="+json.dumps({"fit_mirt":str(inspect.signature(mirt.fit_mirt)),"exports":[n for n in dir(mirt)if any(k in n.lower()for k in("standard","covariance","hessian","oakes"))],"item_calibrations":0,"Monte_Carlo":0}))
for p in root.rglob("*.py"):
 if "estimation"not in str(p):continue
 text=p.read_text()
 if not any(w in p.name for w in("standard","oakes","cov","information","se_"))and not any(w in text for w in("def compute_standard_errors","def estimate_standard_errors")):continue
 try:tree=ast.parse(text)
 except SyntaxError:continue
 print("B2_SE_SOURCE="+str(p.relative_to(root)))
 for node in ast.walk(tree):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))and any(w in node.name.lower()for w in("standard_errors","oakes","information","covariance")):
   lines=text.splitlines();print("\n".join(lines[node.lineno-1:min(node.end_lineno,node.lineno+100)]))
