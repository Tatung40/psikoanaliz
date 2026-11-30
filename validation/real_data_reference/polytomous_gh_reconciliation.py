"""GH49 (B14 native fscores default) vs GH61 (archived Python reference) vs GH241 (library, GH121/GH481-checked)
on the archived R mirt 1.48 polytomous fixtures. Tolerances declared before running: registered calibration_EAP and
calibration_posterior_SD = 1e-3 for same-fit comparisons; end-to-end vs archived R fscores <= 0.02 (unchanged)."""
import sys,json,zlib,base64,io;sys.path.insert(0,'/home/claude/psikoanaliz')
import numpy as np,pandas as pd,mirt
from core.irt_python_mirt_adapter import fit_python_mirt
from core.irt_b14_persons_info import person_scores
from core.irt_binary_persons import binary_person_abilities
d=json.load(open('/home/claude/psikoanaliz/validation/evidence/r_polytomous.json'));out={}
for c in d['cases']:
    m=c['model'];x=pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(c['data']['zlib_base64']))));R=json.loads(zlib.decompress(base64.b64decode(c['R_raw']['zlib_base64'])))
    X=x.to_numpy();C=int(X.max())+1
    o=fit_python_mirt(X,model=m,n_categories=C)                      # B14 fit path (adapter default)
    b14=person_scores({"coded":X,"result":o.fit,"model":m})          # B14 production: fscores default GH49
    lib=binary_person_abilities(o,X)                                 # library production: GH241
    g61=mirt.fscores(o.fit,X,method="EAP",n_quadpts=61)
    t61=np.asarray(g61.theta,float).ravel();s61=np.asarray(g61.standard_error,float).ravel()
    tb,sb=b14['θ'].to_numpy(float),b14['SH(θ)'].to_numpy(float);tl,sl=lib['Yetenek (θ)'].to_numpy(float),lib['SH (θ)'].to_numpy(float)
    sg=-1.0 if np.corrcoef(tl,R['eap'])[0,1]<0 else 1.0;Re,Rs=np.array(R['eap']),np.array(R['eap_se'])
    out[m]=dict(n=len(X),order_equal=bool(len(tb)==len(tl)),
      gh49_vs_gh241_theta=float(abs(tb-tl).max()),gh49_vs_gh241_sd=float(abs(sb-sl).max()),
      gh61_vs_gh241_theta=float(abs(t61-tl).max()),gh61_vs_gh241_sd=float(abs(s61-sl).max()),
      b14_vs_R_theta=float(abs(sg*tb-Re).max()),b14_vs_R_sd=float(abs(sb-Rs).max()),
      lib_vs_R_theta=float(abs(sg*tl-Re).max()),lib_vs_R_sd=float(abs(sl-Rs).max()),
      mean_diff_lib_R=float(abs((sg*tl).mean()-Re.mean())),sd_diff_lib_R=float(abs((sg*tl).std()-Re.std())))
    print(m,{k:(round(v,7) if isinstance(v,float) else v) for k,v in out[m].items()},flush=True)
json.dump(out,open('/tmp/irt/gh_recon.json','w'),indent=1)
