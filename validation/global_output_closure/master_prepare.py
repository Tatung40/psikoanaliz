"""Reuse archived fixed coefficients; no fits or scoring."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/rsm"
OUT.mkdir(parents=True,exist_ok=True)
old=json.loads((ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_text())
(OUT/"point.json").write_text(old["files"]["point.json"])
(OUT/"data.csv").write_text(old["files"]["data.csv"])
