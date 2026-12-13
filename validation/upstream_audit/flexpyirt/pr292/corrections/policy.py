from types import SimpleNamespace as NS
from unittest.mock import patch
import importlib
import numpy as np
from flexpyirt import inference, BAEM
fitmod=importlib.import_module('flexpyirt.fit')
prob=NS(latent=NS(is_eh=False),counts=np.array([1.]))
def run(v,eta=0.,converged=False):return NS(log_posterior=v,eta=np.array([eta]),converged=converged)
for name,runs,grad,bounds,accept in [
 ('loss',[run(10),run(9)],10.,(-1.,1.),False),
 ('nan',[run(float('nan'),converged=True)],0.,(-1.,1.),False),
 ('nonfinite_eta',[run(10,float('inf'),True)],0.,(-1.,1.),False),
 ('stagnation',[run(10)]*5,10.,(-1.,1.),False),
 ('lower_outward',[run(10),run(10)],-10.,(0.,1.),True),
 ('lower_inward',[run(10)]*5,10.,(0.,1.),False),
 ('stationary',[run(10,0.,True)],0.,(-1.,1.),True),
]:
 with patch.object(fitmod,'_run_em',side_effect=[(r,None) for r in runs]), patch.object(inference._core,'_eta_bounds',return_value=tuple(np.array([v]) for v in bounds)),patch.object(inference.jax,'grad',return_value=lambda *args:np.array([grad])):
  try: inference._converged_em(prob,np.zeros(1),BAEM()); accepted=True
  except inference._UnconvergedError: accepted=False
 assert accepted==accept,(name,accepted)
 print(name,'accepted' if accepted else 'rejected')
for name,extra in [('nonfinite_weights',dict(eh_weights=np.array([np.nan]))),('history_decrease',dict(log_posterior_history=np.array([10.,9.]),n_iter=2)),('history_nan',dict(log_posterior_history=np.array([np.nan]),n_iter=1))]:
 r=run(10,0.,True)
 r.__dict__.update(extra)
 with patch.object(fitmod,'_run_em',return_value=(r,None)):
  try: inference._converged_em(prob,np.zeros(1),BAEM()); raise AssertionError(name)
  except inference._UnconvergedError: print(name,'rejected')
