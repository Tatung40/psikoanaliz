import numpy as np, warnings, sys; sys.path.insert(0,"/home/claude/audit"); warnings.simplefilter("ignore")
from fixefa import X,N
import factor_analyzer as fa; from factor_analyzer import FactorAnalyzer as FA
mode=sys.argv[1]
if mode=="D5only":   # original package, communality corrected, phi_ NOT reordered
    FA.get_communalities=lambda s: np.einsum("ij,jk,ik->i",s.loadings_,s.phi_,s.loadings_) if s.phi_ is not None else (s.loadings_**2).sum(1)
h0=FA(3,rotation=None,method="ml").fit(X).get_communalities()
for rot in [None,"varimax","oblimin","quartimin","promax","geomin_obl"]:
    f=FA(3,rotation=rot,method="ml").fit(X); s=f.sufficiency(N)
    ident=np.abs(np.einsum("ij,jk,ik->i",f.loadings_,f.phi_,f.loadings_)-h0).max() if f.phi_ is not None else np.abs((f.loadings_**2).sum(1)-h0).max()
    print(f"{mode:8} {str(rot):10} chi2={s[0]:9.4f} p={s[2]:.4f} |h2-h2_unrot|={np.abs(f.get_communalities()-h0).max():.1e} |diag(L phi_ L')-h2_unrot|={ident:.1e}")
