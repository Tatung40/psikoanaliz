import numpy as np, pandas as pd, json, warnings, sys; sys.path.insert(0,"/home/claude/audit"); sys.path.insert(0,"/home/claude/audit/closure")
from scipy.optimize import minimize
import factor_analyzer as fa; assert "patched" in fa.__file__
from factor_analyzer import ConfirmatoryFactorAnalyzer as CFA, ModelSpecificationParser as MSP
from factor_analyzer.utils import unique_elements
from fix import S1,S as SD,N as N0,exact_data
import oracle as O
from fixtures import FIX
T="/home/claude/src/factor_analyzer/tests"; C="closure"
def run(df,model,**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=CFA(MSP.parse_model_specification_from_dict(df,model),disp=False,**kw).fit(df.values if not kw.get("is_cov_matrix") else df.values)
        se=m.get_standard_errors()
    return m,se,sorted({str(x.message)[:70] for x in w if "disp" not in str(x.message)})
def theta(m):
    msk=m.model.loadings==1; il=np.tril_indices(m.model.n_factors,-1)
    return np.r_[m.loadings_.T[msk.T],m.error_vars_.ravel(),m.factor_varcovs_[il]],msk
def rank_count(m):  # independent count: rank of d(mu, vech Sigma)/d(theta, mu) from oracle's analytic derivatives
    t,msk=theta(m); D=O.dsig(t,msk.astype(int)); il=np.tril_indices(len(D[0]))
    J=np.array([d[il] for d in D]).T; return np.linalg.matrix_rank(J)+m.model.n_variables
def vs_lav(nm,m,se,w):
    lam=pd.read_csv(f"{C}/lav_{nm}_lam.csv"); psi=pd.read_csv(f"{C}/lav_{nm}_psi.csv"); sg=pd.read_csv(f"{C}/lav_{nm}_sigma.csv").values; ft=pd.read_csv(f"{C}/lav_{nm}_fit.csv")
    L=m.loadings_.flatten(order="F"); Ls=se[0].flatten(order="F")
    print(f"{nm:9} conv={m.converged_} it={m.n_iter_:2d} kkt={m.kkt_residual_:.0e} |Sig-lav|={np.abs(m.get_model_implied_cov()-sg).max():.1e} "
          f"|lam|={np.abs(np.abs(L)-np.abs(lam.lam)).max():.1e} psi={np.abs(m.error_vars_.ravel()-psi.psi).max():.1e} "
          f"SE={max(np.nanmax(np.abs(Ls-lam.lamse)),np.nanmax(np.abs(se[1]-psi.psise))) if not np.isnan(se[1]).all() else np.nan:.1e} "
          f"dlogL={m.log_likelihood_-ft.logl[0]:.1e} dAIC={m.aic_-ft.aic[0]:.1e} dBIC={m.bic_-ft.bic[0]:.1e} k={(m.aic_+2*m.log_likelihood_)/2:.0f}/lav{ft.npar[0]}/rank{rank_count(m)}  warn={w}")
print("== repo fixtures vs lavaan ==")
for t,kw in [("test11",{}),("test12",{}),("test13",dict(index_col=0)),("test14",dict(index_col=0))]:
    d=pd.read_csv(f"{T}/data/{t}.csv",**kw); mo=json.load(open(f"{T}/model/{t}.json")); cl=unique_elements([v for f in mo.values() for v in f])
    d=d.loc[cl,cl] if t=="test13" else d[cl]
    vs_lav(t,*run(d,mo,**(dict(is_cov_matrix=True,n_obs=64) if t=="test13" else {})))
print("== special fixtures vs lavaan ==")
for k in ["phi","hey"]:
    d=pd.read_csv(f"{C}/{k}.csv"); vs_lav(k,*run(d,FIX[k][1]))
m,se,w=run(pd.read_csv(f"{C}/hey.csv"),FIX["hey"][1]); print("hey closed form: |lam-(sqrt90,.3/sqrt90,.3/sqrt90)|=%.1e |psi_a+89|=%.1e"%(np.abs(m.loadings_.ravel()-[90**.5,.3/90**.5,.3/90**.5]).max(),abs(m.error_vars_[0,0]+89)))
bd=[(None,None)]*3+[(0.005,None)]*3+[(None,None)]
vs_lav("heybound",*run(pd.read_csv(f"{C}/hey.csv"),FIX["hey"][1],bounds=bd))
Sh=FIX["hey"][0]; f=lambda u: O.F(np.r_[u[:3],.005,u[3:]],Sh,np.ones((3,1),int))
r=minimize(f,[1,.3,.3,.9,.9],method="BFGS",options=dict(gtol=1e-12)); mb=run(pd.read_csv(f"{C}/hey.csv"),FIX["hey"][1],bounds=bd)[0]
tb=np.r_[mb.loadings_.ravel(),mb.error_vars_.ravel()]; g=O.grad(tb,Sh,np.ones((3,1),int))
print("heybound vs oracle(psi_a fixed at bound): %.1e ; KKT: dF/dpsi_a=%.3e (>0 required), |free grad|=%.1e"%(np.abs(tb-np.r_[r.x[:3],.005,r.x[3:]]).max(),g[3],np.abs(np.delete(g,3)).max()))
Dg=np.array([2,.5,3]); ds=pd.read_csv(f"{C}/hey.csv")*Dg; bds=[(None,None)]*3+[(0.005*x*x,None) for x in Dg]+[(None,None)]
ms=run(ds,FIX["hey"][1],bounds=bds)[0]; print("bounded, rescaled data D=(2,.5,3): max rel |est - D-transform| = %.1e"%np.abs(np.r_[ms.loadings_.ravel()/Dg,ms.error_vars_.ravel()/Dg**2]/tb-1).max())
print("== non-identified ridge ==")
m,se,w=run(pd.read_csv(f"{C}/ridge.csv"),FIX["ridge"][1]); t,msk=theta(m); print("conv",m.converged_,"lam",np.round(m.loadings_.ravel(),4),"SE lam",np.round(se[0].ravel(),5),"SE psi",np.round(se[1],5)); print("  warnings:",w, "rank count",rank_count(m),"nominal",(m.aic_+2*m.log_likelihood_)/2)
I=O.expinfo(t,msk.astype(int)); keep=[0,2,3,4,5]; Vr=np.linalg.inv(I[np.ix_(keep,keep)])/300   # g-inverse: fix lambda_b
print("  estimable SEs vs reduced-inverse oracle: lam_a %.1e psi_a %.1e"%(abs(se[0][0,0]-np.sqrt(Vr[0,0])),abs(se[1][0]-np.sqrt(Vr[2,2]))))
print("== scale family & equivariance ==")
mk=np.array([[1,0]]*3+[[0,1]]*3); sp={"F1":list("abc"),"F2":list("def")}
for nm,Sx in [("D-scaled",SD)]+[(f"c={c}",c*c*S1) for c in [1,.5,.27,.1,.01,10]]:
    m=run(pd.DataFrame(exact_data(Sx,N0),columns=list("abcdef")),sp)[0]; tt=O.fit(Sx,mk); th=theta(m)[0]
    print(f"  {nm:8} it={m.n_iter_} conv={m.converged_} max rel err vs oracle={np.abs(th/tt-1).max():.1e} dlogL={m.log_likelihood_-O.loglik(tt,Sx,N0,mk):.1e} |oracle grad|={np.abs(O.grad(th,Sx,mk)).max():.1e}")
