import hashlib,difflib
from pathlib import Path
p=Path('upstream/src/flexpyequate/_standard_errors.py')
old=p.read_bytes()
assert old==Path("validation/upstream_audit/flexpyequate_moment/original.py").read_bytes()
new=Path("validation/upstream_audit/flexpyequate_moment/corrected.py").read_bytes()
patch=''.join(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),fromfile='a/src/flexpyequate/_standard_errors.py',tofile='b/src/flexpyequate/_standard_errors.py'))
Path('/tmp/correction.patch').write_text(patch)
p.write_bytes(new)
print('BASELINE_SHA256',hashlib.sha256(old).hexdigest(),'PATCHED_SHA256',hashlib.sha256(new).hexdigest())
