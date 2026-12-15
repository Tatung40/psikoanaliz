"""Masked accumulation edge cases; no calibration, no new scientific admission."""
import types
from pathlib import Path
import numpy as np
import pytest
from validation.mega_scientific_closure import univariate_kernel as current
from validation.source_reversal import original_bytes

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("case,fixed,common",[
    ("1PL_fixed",True,False),("1PL_common",False,True),
    ("2PL",False,False),("3PL",False,False)])
def test_ordered_masked_accumulation_matches_original_bits(case,fixed,common):
    old=types.ModuleType("_historical_kernel")
    exec(compile(original_bytes(ROOT,"validation/mega_scientific_closure/univariate_kernel.py"),
                 "<exact original kernel>","exec"),old.__dict__)
    cfg=dict(J=3,case=case,fixed=fixed,common=common,n_categories=2,estimation="ML")
    # Includes a missing-only row, a missing-only item, and all nonfinite encodings.
    x=np.array([[0.,1.,np.nan],[1.,np.nan,np.inf],
                [np.nan,0.,-np.inf],[np.nan,np.nan,np.nan]])
    model=lambda:types.SimpleNamespace(set_parameters=lambda **kw:None)
    nodes=np.array([-1.,0.,1.]);weights=np.array([.25,.5,.25])
    parameters=dict(discrimination=np.array([1.1,1.1,1.1]),
                    difficulty=np.array([-.3,.2,.7]),guessing=np.array([.1,.15,.2]))
    v=current.vector(cfg,parameters)
    points=[v.copy(),v.copy()]
    for i in range(len(v)):
        p=v.copy();p[i]+=.005;points.append(p)
    points.extend([v.copy(),v.copy()])
    a=old.function(cfg,model(),x,nodes,weights)
    b=current.function(cfg,model(),x,nodes,weights)
    left=np.array([a(p)for p in points]);right=np.array([b(p)for p in points])
    assert np.isfinite(left).all() and left.tobytes()==right.tobytes()
