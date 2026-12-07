"""Allowlisted item/aggregate/math-pattern proofs only; no response/person rows."""
import base64,hashlib,json
from pathlib import Path
root=Path("validation-output/master/mfrm_fixed");out=Path("validation-output/master/safe_completed");out.mkdir(parents=True,exist_ok=True)
names=("POINT.json","Native_INFORMATION.json","R_INFORMATION.json","Native_TOTALS.json","R_TOTALS.json","NATIVE_TIMING.json","R_TIMING.json","R_TOTALS_RECOVERY_TIMING.json","COMPARISON.json")
proof={n:json.loads((root/n).read_text())for n in names}
assert proof["COMPARISON.json"]["information_passed"]and proof["COMPARISON.json"]["conditional_scores_passed"]
# Report describes aggregate data audit, not rows. Keep original point and all nuisance coordinates.
point=proof["POINT.json"];point.pop("report",None)
(out/"MASTER_MFRM_ARCHIVED_EVIDENCE.json").write_text(json.dumps(dict(run=47666985918,source_information_run=47665826441,proof=proof,scope="Frozen archived mfrmr0.2.4 GH61 four-facet point; NOT TAM compatible; no new calibration or CI coverage"),indent=2))
p=Path("validation-output/master/dif_precision");original=json.loads((p/"INPUT.json").read_text());r=json.loads((p/"R_RAW.json").read_text())
assert len(original)==len(r["rows"])==225
rows=[dict(**a,R2=b["R2"],delta_R2=b["delta_R2"])for a,b in zip(original,r["rows"])]
(out/"MASTER_DIF_R_REFERENCE.json").write_text(json.dumps(dict(rows=rows,version=r["version"],CPU_seconds=r["CPU_seconds"],source_run=47665826526,scalar_likelihood_inputs_not_people=True),indent=2))
for p in sorted(out.glob("*.json")):
 b=p.read_bytes()
 print("MASTER_SAFE_COMPLETED="+json.dumps(dict(name=p.name,sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())))
