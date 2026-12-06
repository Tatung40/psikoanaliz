"""Scientific implementation edits must fail closed before any new score is enabled."""
from pathlib import Path
def test_nominal_math_edit_invalidates_source_locked_availability(tmp_path,monkeypatch):
 import core.irt_nominal_total as N
 assert N.available()
 source=Path(N.__file__).read_text();assert "theta**2"in source
 changed=tmp_path/"nominal.py";changed.write_text(source.replace("theta**2","theta**4",1))
 monkeypatch.setattr(N,"__file__",str(changed))
 assert not N.available()
