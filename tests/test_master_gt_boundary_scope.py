"""Additional runtime boundary pattern guards; no fits or references."""
import io,json
from pathlib import Path
import pandas as pd
from core.generalizability_boundary import audit
def test_unregistered_multiple_zero_and_duplicate_cell_refused():
 e=json.loads((Path(__file__).resolve().parents[1]/"validation/gtheory_advanced/evidence.json").read_text());prefix="test_independent_r_reml_mappin4/"
 f={v["path"][len(prefix):]:v["content"]for v in e["files"]if v["path"].startswith(prefix)}
 d=pd.read_csv(io.StringIO(f["normalized.csv"]));s=json.loads(f["settings.json"]);d.score=d.score*s["score_scale"]+s["score_center"];v=pd.read_csv(io.StringIO(f["python_variance.csv"])).set_index("source")
 bad=v.copy();bad.loc["r","Variance"]=0
 assert not audit(d,bad,"p x (i:r)")["passed"]
 dup=d.copy();dup.iloc[1]=dup.iloc[0]
 assert not audit(dup,v,"p x (i:r)")["passed"]
