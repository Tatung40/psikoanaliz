import numpy as np,json
from scipy.optimize import minimize
import kl as KLm
from geo import *
T=truth(4);d=json.load(open('kl.json'))
def put(par,j,ks,vals):
    for g in range(3):
        for k,v in zip(ks,vals):par[g][j][k]=v
par=[t.copy() for t in T]
put(par,0,(0,1,2,3),[5]+d['M1 a=5']['point']);put(par,3,(0,1,2,3),[5]+d['M4 a=5']['point'])
put(par,10,(0,1,2,3),d['M11 u=.5']['point']+[.5]);put(par,8,(0,1,2,3),[5]+d['M9 a=5']['point'])
print('four anchors on walls simultaneously (M1,M4,M9 a=5; M11 u=.5): n*KL=%.3f lambda=%.3e'%(400*KLm.kl(par),KLm.holdout(par)))
f=lambda x:KLm.kl(KLm.build([((0,1,2),0,0),((0,1,2),0,2),((0,1,2),0,1),((0,1,2),0,3)],[5,.5]+list(x)))
r=minimize(f,[-1,.9],method='L-BFGS-B',bounds=[(-6,6),(.5,1)],options=dict(ftol=1e-15,gtol=1e-12))
p2=KLm.build([((0,1,2),0,0),((0,1,2),0,2),((0,1,2),0,1),((0,1,2),0,3)],[5,.5]+list(r.x))
print('M1 a=5 and g=.5 jointly (replicate-2 corner): b,u=',np.round(r.x,4),' n*KL=%.3f lambda=%.3e'%(400*r.fun,KLm.holdout(p2)))
