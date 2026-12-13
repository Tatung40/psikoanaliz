import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from scipy.stats import chi2
from fixefa import X as XE
from fix import exact_data
from factor_analyzer import FactorAnalyzer as FA, Rotator, ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
print("sufficiency p-values: unrotated",chi2.sf(4.3131,12)," oblimin",chi2.sf(22.8475,12))
L0=FA(3,rotation=None,method="ml").fit(XE).loadings_; np.savetxt("L0.csv",L0,delimiter=",")
for nm,kw in [("equamax default",dict(method="equamax")),("quartimax",dict(method="quartimax")),("equamax kappa=m/2p",dict(method="equamax",kappa=3/18))]:
    np.savetxt(f"rot_{nm.split()[0]}{len(kw)}.csv",Rotator(**kw).fit_transform(L0),delimiter=",")
eqd,qm,eqk=[np.loadtxt(f,delimiter=",") for f in ("rot_equamax1.csv","rot_quartimax1.csv","rot_equamax2.csv")]
print("max|equamax(default) - quartimax| =",np.abs(eqd-qm).max(),"   max|equamax(default)-equamax(kappa=m/2p)| =",np.abs(eqd-eqk).max())
# CFA Heywood: one factor, p=3, just-identified; exact MLE lambda1^2 = s12 s13/s23 = 1.2 -> psi1 = -0.2
S=np.array([[1,.6,.6],[.6,1,.3],[.6,.3,1]]); Xh=exact_data(S,300)
sp=MSP.parse_model_specification_from_dict(pd.DataFrame(Xh,columns=list("abc")),{"F":list("abc")})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m=CFA(sp,disp=False).fit(Xh); se=m.get_standard_errors()
print("Heywood: lambda",np.round(m.loadings_.ravel(),4),"(exact",np.round([np.sqrt(1.2),.5/np.sqrt(1.2),.5/np.sqrt(1.2)],4),") psi",np.round(m.error_vars_.ravel(),4),"warnings:",[str(x.message)[:40] for x in w if "disp" not in str(x.message)])
# near-unidentified: s23 -> 0 makes lambda1 unbounded (MLE does not exist)
S2=np.array([[1,.3,.3],[.3,1,1e-3],[.3,1e-3,1]]); X2=exact_data(S2,300)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m2=CFA(sp,disp=False).fit(X2); se2=m2.get_standard_errors()
print("near-singular: lambda",np.round(m2.loadings_.ravel(),3),"psi",np.round(m2.error_vars_.ravel(),3),"SE lambda",np.round(se2[0].ravel(),3),"warnings:",[str(x.message)[:60] for x in w if "disp" not in str(x.message)])
np.savetxt("X2.csv",X2,delimiter=",",header="a,b,c",comments="",fmt="%.17g")
