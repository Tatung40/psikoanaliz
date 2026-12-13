import numpy as np, pandas as pd, warnings
from fix import S,N,X
from oracle import *
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
mask=np.array([[1,0]]*3+[[0,1]]*3)
t=fit(S,mask); p=6; q=len(t)
lav=pd.read_csv("lav.csv"); lf=pd.read_csv("lavfit.csv"); ix=list(range(12))+[14]
lavest,lavse,lavseo=[lav[c].values[ix] for c in ("est","se","seo")]
print("oracle |grad|",np.abs(grad(t,S,mask)).max()," |oracle-lavaan est|",np.abs(t-lavest).max())
Ie=expinfo(t,mask); se_e=np.sqrt(np.diag(np.linalg.inv(Ie))/N)
Io=obsinfo_mp(t,S,mask); se_o=np.sqrt(np.diag(np.linalg.inv(Io))/N)
print("SE exp: oracle-lavaan",np.abs(se_e-lavse).max(),"  SE obs: oracle-lavaan",np.abs(se_o-lavseo).max(), " max|obs/exp-1|",np.abs(se_o/se_e-1).max())
ll=loglik(t,S,N,mask); k=q+p
print("oracle logl",ll," lavaan",lf.logl[0]," k",k,"lavaan npar",lf.npar[0]," AIC",-2*ll+2*k,lf.aic[0]," BIC",-2*ll+np.log(N)*k,lf.bic[0])
df=pd.DataFrame(X,columns=[f"V{i}" for i in range(1,7)])
spec=MSP.parse_model_specification_from_dict(df,{"F1":["V1","V2","V3"],"F2":["V4","V5","V6"]})
c=CFA(spec,disp=False).fit(X)
pk=np.r_[c.loadings_[:3,0],c.loadings_[3:,1],c.error_vars_.ravel(),c.factor_varcovs_[1,0]]
print("pkg est - oracle",np.abs(pk-t).max())
lse,ese=c.get_standard_errors(); pkse=np.r_[lse[:3,0],lse[3:,1],ese]
print("pkg SE vs oracle expected: max rel err",np.abs(pkse/se_e[:12]-1).max())
print("pkg logl",c.log_likelihood_,"| pkg AIC",c.aic_,"| pkg BIC",c.bic_)
print("pkg implied k =",(c.aic_+2*c.log_likelihood_)/2, " correct k =",k)
np.save("t_or.npy",t)
