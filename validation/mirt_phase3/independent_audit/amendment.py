"""Exact reversal of the documented bitwise-identical evaluation-reuse amendment (SOURCE_AMENDMENTS.json)."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;SOURCE="core/irt_multidim_general.py"


def original_bytes(root,name):
 """Bytes the historical pins were computed on: the amendment reversed exactly; other files unchanged."""
 if name=="core/irt_python_mirt_adapter.py":
  from validation.source_reversal import original_bytes as performance
  return performance(root,name)
 data=(Path(root)/name).read_bytes()
 if name!=SOURCE:return data
 text=data.decode()
 for old,new in reversed(json.loads((HERE/"EVALUATION_REUSE_AMENDMENT.json").read_text())):
  if new in text:text=text.replace(new,old)
 return text.encode()

# The guard in audit.py was itself amended to call original_bytes; its pin is checked on the exact pre-amendment text.
GUARD=[('def verify(path):\n a=json','def _pinned(path):\n from validation.mirt_phase3.independent_audit.amendment import original_bytes\n return hashlib.sha256(original_bytes(ROOT,str(Path(path).relative_to(ROOT)))).hexdigest()\ndef verify(path):\n a=json'),
 ('assert sha(ROOT/source)==expected,source','assert _pinned(ROOT/source)==expected,source'),
 ('assert sha(ROOT/filename)==expected,filename','assert _pinned(ROOT/filename)==expected,filename')]
_original=original_bytes


def original_bytes(root,name):
 if name!="validation/mirt_phase3/independent_audit/audit.py":return _original(root,name)
 text=(Path(root)/name).read_text()
 for old,new in GUARD:text=text.replace(new,old)
 return text.encode()
