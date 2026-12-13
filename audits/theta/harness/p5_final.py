import numpy as np, mpmath as mp, itertools, json, warnings
import theta as T; from theta import models as TM; from fx import *
tag="PATCHED" if "patched" in T.__file__ else "ORIGINAL"; print("=====",tag,"=====")
X2=expected_data(A,B,N=2000); m0=T.fit(X2,"2PL"); m1=T.fit(X2,"2PL",prior_mean=50.,prior_sd=10.)
pats=np.array([[1,1,1,0,0,0],[1,1,1,1,1,0],[0,1,0,1,0,0]],float)
with warnings.catch_warnings(): warnings.simplefilter("ignore")
t0,_=T.score(pats,m0.a,m0.b,m0.c,m0.d,method="ML"); t1,_=T.score(pats,m1.a,m1.b,m1.c,m1.d,method="ML",prior_mean=50.,prior_sd=10.)
print("ML on T-metric:",np.round(t1,4)," expected",np.round(10*t0+50,4)); print("model.score EAP on T-metric:",np.round(m1.score(pats)[0],4)," expected",np.round(10*m0.score(pats)[0]+50,4))
X3=expected_data(A,B,C3,N=3000); m3=T.fit(X3,"3PL",tol=1e-9,max_iter=100000)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); se=m3.standard_errors(X3)
print("3PL SE(a)",np.round(se["a"],4),"SE(c)",np.round(se["c"],4),"| warnings:",[str(x.message)[:60] for x in w])
if tag=="PATCHED":
    sp=m3.standard_errors(X3,information="posterior"); print("3PL posterior-information SE(a)",np.round(sp["a"],4),"SE(c)",np.round(sp["c"],4))
ref=json.load(open("oracle_3pl_scores.json")); P=np.array(list(itertools.product([0,1],repeat=6)),float)
with warnings.catch_warnings(): warnings.simplefilter("ignore"); th,_=T.score(P,A,B,C3,np.ones(6),method="ML")
r=np.array([np.nan if v is None else v for v in ref["ml_3pl"]]); fin=np.isfinite(th)
print("3PL ML (64 patterns): finite estimates %d; wrong finite (|err|>1e-6 or no attained sup) %d; max err on correct %.1e"%(fin.sum(),np.sum(fin&(~np.isfinite(r)|(np.abs(th-np.nan_to_num(r))>1e-6))),np.nanmax(np.abs(th[fin&np.isfinite(r)]-r[fin&np.isfinite(r)]))))
with warnings.catch_warnings(): warnings.simplefilter("ignore"); th,se=T.score(np.array([[0.,1.]]),np.array([1.7,1.7]),np.array([-1.,1.]),np.array([.25,.25]),np.ones(2),method="ML")
print("theorem pattern: ML",th,"SE",se)
mp.mp.dps=40; z=np.linspace(-20.7,20.7,2001); Pj=np.asarray(TM.sigmoid(z)); Pm=np.array([float(1/(1+mp.e**(-mp.mpf(v)))) for v in z])
print("sigmoid via tanh: max rel err of P over P>=1e-9: %.1e ; of 1-P: %.1e"%(np.max(np.abs(Pj/Pm-1)),np.max(np.abs((1-Pj)/(1-Pm)-1))))
