import numpy as np, pandas as pd, warnings, jax, jax.numpy as jnp; warnings.simplefilter("ignore")
import theta as T; from theta import info as TI
X=np.loadtxt("X3pl.csv",delimiter=",",skiprows=1)
mr=pd.read_csv("mirt_3PL_prior.csv"); mr.columns=["a","b","g","u","sa","sb","sg","su"]
for tol in [1e-4,1e-9]:
    m=T.fit(X,"3PL",tol=tol,max_iter=100000); r=m._r; se=m.standard_errors(X)
    vec=jnp.r_[jnp.asarray(m.a),jnp.asarray(m.b),jnp.asarray(m.c)]; f=lambda v: TI._neg_marginal_ll(v,jnp.asarray(X),jnp.asarray(1-X),r.nodes,jnp.log(r.weights),r.spec,6)
    H=np.asarray(jax.hessian(f)(vec)); g=np.asarray(jax.grad(f)(vec)); ev=np.linalg.eigvalsh(H); V=np.linalg.inv(H)
    lp=lambda c: (2-1)/c**2+(8-1)/(1-c)**2     # -d2/dc2 log Beta(2,8) density
    Hpost=H.copy(); Hpost[12:,12:]+=np.diag(lp(m.c)); sep=np.sqrt(np.diag(np.linalg.inv(Hpost)))
    print(f"tol={tol:g}: it={m.n_iter} conv={m.converged} | |est-mirt|max a {np.abs(m.a-mr.a).max():.3f} b {np.abs(m.b-mr.b).max():.3f} c {np.abs(m.c-mr.g).max():.3f}")
    print(f"   lik-Hessian at MAP: eig min {ev.min():.3g}  |grad loglik| {np.abs(g).max():.3g}  negative var(c): {(np.diag(V)[12:]<0).sum()}  theta SE(c) {np.round(se['c'],4)}")
    print(f"   posterior-information SE(c) {np.round(sep[12:],4)}  mirt SE(g) {np.round(mr.sg.values,4)}")
    print(f"   theta SE(a) {np.round(se['a'],3)} posterior {np.round(sep[:6],3)} mirt {np.round(mr.sa.values,3)}")
