import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from fix import S1,N,exact_data
from oracle import expinfo, loglik, fit
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
cols=list("abcdef"); X=exact_data(S1,N); df=pd.DataFrame(X,columns=cols)
def run(model,mask):
    spec=MSP.parse_model_specification_from_dict(df,model); m=CFA(spec,disp=False).fit(X)
    th=np.r_[m.loadings_.T[mask.T==1],m.error_vars_.ravel(),m.factor_varcovs_[np.tril_indices(2,-1)]]
    se=np.sqrt(np.diag(np.linalg.inv(expinfo(th,mask)))/N)
    lse,ese=m.get_standard_errors(); pk=np.r_[lse.T[mask.T==1],ese]
    nf=len(th); k=nf+6; ll=loglik(th,S1,N,mask)
    print(f"free={nf:2d} SE max rel err={np.abs(pk/se[:len(pk)]-1).max():.1e} | logL pkg {m.log_likelihood_:.3f} oracle {ll:.3f} | AIC pkg {m.aic_:.2f} correct {-2*ll+2*k:.2f} | k_pkg={(m.aic_+2*m.log_likelihood_)/2:.0f} k={k}")
    return m
base={"F1":list("abc"),"F2":list("def")}
m0=run(base,np.array([[1,0]]*3+[[0,1]]*3))
cross={"F1":list("abcd"),"F2":list("def")}   # free one cross-loading (d on F1)
m1=run(cross,np.array([[1,0]]*3+[[1,1]]+[[0,1]]*2))
