import numpy as np, scipy
from scipy.optimize import minimize
def fg(x):
    x=float(x[0]); z=min(1.,max(0.,4*(x-.75)))
    return 10*(x-.6)**2+1e100*z*z*(3-2*z), np.array([20*(x-.6)+24e100*z*(1-z)])
r=minimize(fg,[.5],jac=True,method='L-BFGS-B',bounds=[(0,1)],
  options=dict(ftol=100*np.finfo(float).eps,gtol=1e-8,maxcor=5))
print("scipy",scipy.__version__,"x=",r.x,"success=",r.success,"status=",r.status,"msg=",r.message,"nfev=",r.nfev,"jac=",r.jac)
