import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from fix import S1,N,exact_data
from oracle import fit, loglik
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
perm=[0,3,1,4,2,5]                 # data columns a..f: true F1={a,c,e}, F2={b,d,f}
Sp=S1[np.ix_(perm,perm)]; X=exact_data(Sp,N); df=pd.DataFrame(X,columns=list("abcdef"))
spec=MSP.parse_model_specification_from_dict(df,{"F1":list("ace"),"F2":list("bdf")})
print("spec.variable_names:",spec.variable_names); print("mask rows:",spec.loadings[:,0])
m=CFA(spec,disp=False).fit(df)                     # user passes the DataFrame, as in docs
print("pkg logL",round(m.log_likelihood_,3))
true_mask=np.array([[1,0],[0,1]]*3); wrong_mask=np.array([[1,0]]*3+[[0,1]]*3)
for nm,mk in [("intended model",true_mask),("model actually fitted",wrong_mask)]:
    t=fit(Sp,mk); print(f"{nm:22} oracle logL {loglik(t,Sp,N,mk):.3f}")
