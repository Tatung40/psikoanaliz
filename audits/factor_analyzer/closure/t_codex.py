import numpy as np, pandas as pd, warnings, sys
import factor_analyzer as fa; tag="PATCHED" if "patched" in fa.__file__ else "ORIGINAL"; print("==",tag,"==")
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP, Rotator
def W(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r=f()
    return r,sorted({str(x.message)[:60] for x in w if "disp" not in str(x.message)})
# 1. fixed loading via bounds (lo=hi=.8)
d=pd.read_csv("closure/fixed.csv"); sp=MSP.parse_model_specification_from_dict(d,{"F":list("abcd")}); lv=pd.read_csv("closure/lav_fixed.csv")
bd=[(.8,.8)]+[(None,None)]*3+[(None,None)]*4+[(None,None)]
(m,se),w=W(lambda:(lambda m:(m,m.get_standard_errors()))(CFA(sp,bounds=bd,disp=False).fit(d.values)))
print("fixed loading: est lam_a=%.4f SE lam_a=%.5f (lavaan 0) | max|SE-lavaan| lam %.1e psi %.1e | max|est-lavaan| %.1e"%(m.loadings_[0,0],se[0][0,0],np.abs(se[0].ravel()-lv.lamse).max(),np.abs(se[1]-lv.psise).max(),np.abs(np.r_[m.loadings_.ravel(),m.error_vars_.ravel()]-np.r_[lv.lam,lv.psi]).max()),w)
# 2. refit with fewer rows keeps N?
B=pd.read_csv("closure/big.csv").values; sp4=MSP.parse_model_specification_from_dict(pd.DataFrame(B,columns=list("abcd")),{"F":list("abcd")})
m=CFA(sp4,disp=False); m.fit(B); m.fit(B[:500]); print("refit on 500 rows: n_obs=%d SE(lam_a)=%.6f (lavaan N=500: 0.046187)"%(m.n_obs,m.get_standard_errors()[0][0,0]))
# 3. two-indicator (structurally non-identified)
d2=pd.read_csv("closure/two.csv"); (m2,se2),w=W(lambda:(lambda m:(m,m.get_standard_errors()))(CFA(MSP.parse_model_specification_from_dict(d2,{"F":["a","b"]}),disp=False).fit(d2.values)))
print("two-indicator SE:",se2[0].ravel(),se2[1],w)
# 4. oblimin gamma=.5 vs GPArotation (same start, eps)
L=np.loadtxt("L0.csv",delimiter=","); r=Rotator(method="oblimin",gamma=.5); A=r.fit_transform(L)
G=pd.read_csv("closure/gpa_g05_L.csv").values; P=pd.read_csv("closure/gpa_g05_Phi.csv").values
print("oblimin gamma=.5: max|L-GPA|=%.2e max|Phi-GPA|=%.2e  Phi offdiag=%s"%(np.abs(A-G).max(),np.abs(r.phi_-P).max(),np.round(r.phi_[np.tril_indices(3,-1)],4)))
