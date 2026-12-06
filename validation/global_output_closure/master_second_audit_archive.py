"""Read completed transitive audit only; no model import, no experiments."""
import base64,gzip,hashlib,json
from pathlib import Path
root=Path("validation-output/master/second_transitive");raw=(root/"TRANSITIVE_INVENTORY.json").read_bytes();d=json.loads(raw)
p=root/"TRANSITIVE_INVENTORY.json.gz";p.write_bytes(gzip.compress(raw,mtime=0))
risk=dict(dynamic_and_binding_risks=d["dynamic_and_binding_risks"],missing_evidence_paths=d["reconciliation"]["missing_literal_evidence_paths"],distribution_missing=d["external_distributions"]["missing_required_distributions"],source_candidates_are_defects=False)
(root/"RISK_REVIEW.json").write_text(json.dumps(risk,indent=2));print("SECOND_TRANSITIVE_RISKS="+json.dumps(risk))
for p in (root/"SUMMARY.json",root/"TRANSITIVE_INVENTORY.json.gz",root/"RISK_REVIEW.json"):
 b=p.read_bytes();print("SECOND_AUDIT_FILE="+json.dumps(dict(name=p.name,sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
