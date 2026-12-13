import numpy as np, pandas as pd, warnings
from fix import S1,N,exact_data
from oracle import fit, loglik
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
mask=np.array([[1,0]]*3+[[0,1]]*3); t1=fit(S1,mask); l1=loglik(t1,S1,N,mask)
spec=MSP.parse_model_specification_from_dict(pd.DataFrame(np.zeros((2,6)),columns=list("abcdef")),{"F1":list("abc"),"F2":list("def")})
print(" c     | max|est-oracle| | pkg logL      oracle logL    | converged")
for c in [1,2,3,0.5,0.2,0.1,0.01]:
    X=exact_data(c*c*S1,N)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=CFA(spec,disp=False).fit(X)
    pk=np.r_[m.loadings_[:3,0],m.loadings_[3:,1],m.error_vars_.ravel(),m.factor_varcovs_[1,0]]
    tc=np.r_[c*t1[:6],c*c*t1[6:12],t1[12]]
    print(f"{c:6} | {np.abs(pk-tc).max():.2e}        | {m.log_likelihood_:12.4f} {l1-N*6*np.log(c):12.4f} | {not any('converge' in str(x.message) for x in w)}")
