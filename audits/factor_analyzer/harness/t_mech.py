import numpy as np, pandas as pd, warnings
from fix import S1,N,exact_data
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
spec=MSP.parse_model_specification_from_dict(pd.DataFrame(np.zeros((2,6)),columns=list("abcdef")),{"F1":list("abc"),"F2":list("def")})
for c in [0.5,0.1]:
    X=exact_data(c*c*S1,N); m=CFA(spec,disp=False).fit(X); Sg=m.get_model_implied_cov()
    ev=np.linalg.eigvalsh(Sg); sgn,ld=np.linalg.slogdet(Sg)
    raw=N/2*(6*np.log(2*np.pi)+ld+np.trace(m.cov_@np.linalg.inv(Sg)))
    print(f"c={c}: phi21={m.factor_varcovs_[1,0]:.3f} eig(Sigma_hat)={np.round(ev,4)} sign det={sgn:+.0f} unclipped -logL={raw:.1f}  psi_min={m.error_vars_.min():.4f}")
