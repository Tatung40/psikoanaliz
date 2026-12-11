"""Exact adapter source view for frozen pre-batching evidence; all other bytes strict.

ADAPTER_REVERSAL is the documented SOURCE_REVERSALS.json pair (amended, original).
Only that reviewed textual replacement is reversed. Extra edits remain visible.
Repo-owned module ships with every offline runtime; no Git/network dependency.
"""
from pathlib import Path

ADAPTER_REVERSAL = ["    from core.irt_4pl_batch_runtime import fit as _guarded_4pl_fit\n    result=_guarded_4pl_fit(mirt,x.astype(int),kwargs,eligible=(model==\"4PL\" and estimation==\"MAP\" and not common_discrimination and start_values is None and accelerate==\"none\"))\n","    result=mirt.fit_mirt(x.astype(int),**kwargs)\n"]
def original_bytes(root, name):
    raw=(Path(root)/name).read_bytes()
    if name != "core/irt_python_mirt_adapter.py":
        return raw
    amended, original=ADAPTER_REVERSAL
    return raw.decode("utf-8").replace(amended, original).encode("utf-8")
