import numpy as np, warnings; warnings.simplefilter("ignore")
from fixefa import X,N
from factor_analyzer import FactorAnalyzer as FA
h2_ref=np.array([0.645106,0.487473,0.6286,0.560709,0.361698,0.250089,0.484266,0.30585,0.206143])
for rot in [None,"varimax","oblimin","promax","quartimin"]:
    f=FA(3,rotation=rot,method="ml").fit(X); Lm=f.loadings_; P=f.phi_
    h_pkg=f.get_communalities(); h_true=np.diag(Lm@P@Lm.T) if P is not None else (Lm**2).sum(1)
    st=f.sufficiency(N)
    msg=f"{str(rot):9} | max|h2_pkg-h2_psych|={np.abs(h_pkg-h2_ref).max():.4f} | chi2={st[0]:8.4f} df={st[1]}"
    if P is not None:
        Pd=np.linalg.solve(Lm.T@Lm,Lm.T@f.structure_)   # Phi implied by the package's own structure_ = L Phi
        msg+=f" | phi_ lower={np.round(P[np.tril_indices(3,-1)],4)} vs implied-by-structure_={np.round(Pd[np.tril_indices(3,-1)],4)}"
        msg+=f" | max|diag(L Phi_ L')-h2_psych|={np.abs(h_true-h2_ref).max():.4f} | max|diag(L Phi_impl L')-h2_psych|={np.abs(np.diag(Lm@Pd@Lm.T)-h2_ref).max():.1e}"
    print(msg)
