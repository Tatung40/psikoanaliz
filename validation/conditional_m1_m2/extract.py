"""Restore exact captured binary arrays and endpoint CSVs in an empty scratch copy."""
import json, base64, hashlib, zlib
from pathlib import Path
for path, item in json.loads(Path("raw.json").read_text()).items():
    assert path in ("nodes.bin","python_m1.csv","r_m1.csv")
    data=zlib.decompress(base64.b64decode(item["body"]))
    assert hashlib.sha256(data).hexdigest()==item["sha"]
    with open(path,"xb") as f:
        f.write(data)
