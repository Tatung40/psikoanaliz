from types import SimpleNamespace
from unittest.mock import patch
import importlib
import numpy as np
from test_m4_scoring import _fixed_3pl
import pandas as pd
import jax.numpy as jnp
from flexpyirt import inference, BAEM
# Exact reparameterization of original finite-mode example.
s=1000.; center=2.015625
r=_fixed_3pl([3*s,s],[-3*s*center,-s*center],[.2,.2])
y=pd.DataFrame([[1,0]],columns=['c1','c2'])
print('narrow ML',r.score(y,method='ML').to_string(),flush=True)
print('exact finite optimum',center+(2.346364765199-2)/s,'L .262126578, left limit .16',flush=True)
# Unit tests of convergence acceptance policy, not actual EM trajectories.
fitmod=importlib.import_module('flexpyirt.fit')
for name,values,converged in [('loss',[10.,9.],False),('nan_converged',[float('nan')],True),('stall',[10.,10.],False)]:
 runs=[(SimpleNamespace(converged=converged,log_posterior=v,eta=np.zeros(1)),None) for v in values]
 with patch.object(fitmod,'_run_em',side_effect=runs):
  out=inference._converged_em(None,np.zeros(1),BAEM())
 print('policy',name,'accepted',out.log_posterior,flush=True)
# Concavity is true for the listed built-in logistic families, excluding testlets.
from flexpyirt._scoring import _concave_in_theta
from flexpyirt.items import DichotomousKernel,GradedKernel,GPCMKernel,NominalKernel
for k in [DichotomousKernel(),GradedKernel(3),GPCMKernel(3),NominalKernel(3)]:
 print('concavity classification',type(k).__name__,_concave_in_theta(SimpleNamespace(copulas=(),families=[SimpleNamespace(kernel=k)])))
