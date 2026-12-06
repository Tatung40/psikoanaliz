"""Scientific kernel source anchor; expensive/reference-backed cases remain mandatory dedicated CI."""
import hashlib,json
from pathlib import Path
def test_validated_WLE_source_anchor_unchanged():
 root=Path(__file__).resolve().parents[1]
 p=json.loads((root/"validation/global_output_closure/MASTER_SECOND_WLE_SOURCE_GUARDS.json").read_text())
 assert hashlib.sha256((root/p["validated_kernel"]).read_bytes()).hexdigest()==p["validated_kernel_sha256"]
 assert p["original_gradient_gate"]==1e-5 and p["boundary_exclusion"]==1e-4 and p["no_tanh_gradient_success_substitution"]
