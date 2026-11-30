"""Real-data comparison: EserPsychometrics (app code paths) vs independent R mirt with ShinyItemAnalysis 1.6.0 settings.
Tolerances declared BEFORE inspecting differences (two independent EM implementations, EM TOL 1e-4):
 item a/b <= 0.05; c/d <= 0.02; logLik <= 0.5 (AIC/BIC follow); end-to-end theta <= 0.02;
 fixed-item-parameter EAP theta <= 1e-3 and SE <= 1e-3; ICC <= 0.01; IIF/TIF relative <= 0.02.
"""
import sys, json; sys.path.insert(0,'/home/claude/psikoanaliz')
import numpy as np, pandas as pd
from core.irt_python_mirt_adapter import fit_python_mirt
from core.irt_python_mirt_report import build_report
from core.irt_binary_persons import binary_person_abilities
from core.irt_person_abilities import person_abilities
TOL=dict(ab=.05,cd=.02,ll=.5,theta=.02,fixed=1e-3,icc=.01,info=.02)
R=json.load(open('/tmp/irt/r_ref.json'))
xr=pd.read_csv('/tmp/irt/scored_r.csv'); xp=pd.read_csv('/tmp/irt/scored_py.csv')
scoring_equal=bool((xr.to_numpy()==xp.to_numpy()).all()); items=list(xp.columns); x=xp.to_numpy()
th=np.linspace(-4,4,161)
def curves(a,b,c,d):
    a,b,c,d=map(np.asarray,(a,b,c,d)); P=c+(d-c)/(1+np.exp(-a*(th[:,None]-b)))
    Ps=1/(1+np.exp(-a*(th[:,None]-b))); dP=(d-c)*a*Ps*(1-Ps); I=dP**2/(P*(1-P)); return P,I
rows=[];out={'scoring_identical':scoring_equal}
for m in ['1PL','2PL','3PL','4PL']:
    r=R[m]; kw=dict(model=m,n_quadpts=61,common_discrimination=(m=='1PL'))
    if m=='4PL': kw.update(tol=1e-10,max_iter=50000)          # app default solver for 4PL
    o=fit_python_mirt(x,estimation='ML',**kw)                   # ML vs ML (SIA: ML, no priors)
    rep=build_report(o,model=m,items=items,theta=th); P=rep.parameters
    try:
        ppl=binary_person_abilities(o,x) if m in('3PL','4PL') else person_abilities(x,rep.curves,model=m)
        pt=ppl['Yetenek (θ)'].to_numpy(float); pse=ppl['SH (θ)'].to_numpy(float); perr=None
    except Exception as e: pt=pse=None; perr=str(e)
    ra,rb,rc,rd=map(np.asarray,(r['a'],r['b'],r['g'],r['u']))
    Pr,Ir=curves(ra,rb,rc,rd); Pp,Ip=curves(P.a,P.b,P.c,P.d)
    d=dict(model=m,py_conv=bool(rep.metadata['Yakınsama']),r_conv=r['converged'],py_iter=rep.metadata['İterasyon'],r_iter=r['iterations'],
           da=float(np.max(abs(P.a-ra))),db=float(np.max(abs(P.b-rb))),dc=float(np.max(abs(P.c-rc))),dd=float(np.max(abs(P.d-rd))),
           ll_py=rep.metadata['LogLik'],ll_r=r['logLik'],dll=rep.metadata['LogLik']-r['logLik'],dAIC=rep.metadata['AIC']-r['AIC'],dBIC=rep.metadata['BIC']-r['BIC'],
           dtheta=None if pt is None else float(np.max(abs(pt-np.asarray(r['theta'])))),
           dse=None if pse is None else float(np.max(abs(pse-np.asarray(r['se'])))),
           py_valid=0 if pt is None else int(np.isfinite(pt).sum()), r_valid=int(np.isfinite(r['theta']).sum()), person_error=perr,
           dicc=float(np.max(abs(Pp-Pr))), diif=float(np.max(abs(Ip-Ir))/np.max(Ir)), dtif=float(np.max(abs(Ip.sum(1)-Ir.sum(1)))/np.max(Ir.sum(1))),
           r_secondorder=r['secondordertest'])
    # fixed parameters: R fscores with the app's (default-estimator) item parameters vs app person scores
    py=json.load(open('/tmp/irt/py_1PL_2PL_3PL_4PL.json'))[m]
    if 'fixed_theta' in r and 'persons' in py:
        d['fixed_dtheta']=float(np.max(abs(np.asarray(py['persons']['Yetenek (θ)'])-np.asarray(r['fixed_theta']))))
        d['fixed_dse']=float(np.max(abs(np.asarray(py['persons']['SH (θ)'])-np.asarray(r['fixed_se']))))
    d['pass_items']=d['da']<=TOL['ab'] and d['db']<=TOL['ab'] and d['dc']<=TOL['cd'] and d['dd']<=TOL['cd']
    d['pass_ll']=abs(d['dll'])<=TOL['ll']; d['pass_theta']=d['dtheta'] is not None and d['dtheta']<=TOL['theta']
    d['pass_curves']=d['dicc']<=TOL['icc'] and d['diif']<=TOL['info'] and d['dtif']<=TOL['info']
    rows.append(d); print({k:(round(v,6) if isinstance(v,float) else v) for k,v in d.items()},flush=True)
out['rows']=rows; out['tol']=TOL; json.dump(out,open('/tmp/irt/compare.json','w'),default=str)
